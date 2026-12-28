"""Client-side benchmark: real HTTP/SSE, closed-loop and trace-driven arrivals.

Emits raw client observations (including 429 failures), run metadata, and
summary. Does not pretend SSE chunks always equal individual model tokens.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

import httpx

if __package__ in (None, ""):
    package = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(package.parent if package.name == "flexengine" else package))

from flexengine.research.benchmark.statistics import summarize_requests, validate_sample_counts


def save_workload_trace(path: Path, identity: str, workload: list[dict], *, arrival_window_s=None) -> None:
    data = {"trace_identity": identity, "requests": workload}
    if arrival_window_s is not None:
        data["arrival_window_s"] = arrival_window_s
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf8")


def load_workload_trace(path: Path, identity: str) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf8"))
    if data.get("trace_identity") != identity:
        raise ValueError("trace identity mismatch")
    requests = data.get("requests")
    if not isinstance(requests, list):
        raise TypeError("invalid workload trace")
    return requests


def build_or_load_workload(
    workload: str,
    requests: int,
    max_output_tokens: int,
    seed: int,
    input_path: Path | None,
    output_path: Path | None,
    trace_identity: str,
    prefix_ratio: int = 0,
) -> list[dict]:
    if input_path is not None:
        loaded = load_workload_trace(input_path, trace_identity)
        if len(loaded) != requests:
            raise ValueError(f"workload trace has {len(loaded)} requests, expected {requests}")
        return loaded
    rng = random.Random(seed)
    generated = []
    for serial in range(requests):
        prompt_tokens, requested_output_tokens = make_workload(workload, rng)
        prompt = (
            build_shared_prompt(prompt_tokens, prefix_ratio, serial, rng)
            if workload == "w5" else build_prompt(prompt_tokens, rng)
        )
        generated.append(
            {
                "serial": serial,
                "slo_class": "short" if prompt_tokens < 512 else "long",
                "prompt": prompt,
                "max_output_tokens": min(requested_output_tokens, max_output_tokens),
            }
        )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        save_workload_trace(output_path, trace_identity, generated)
    return generated


def build_prompt(target_tokens, rng):
    # Approximate only; actual tokens must be measured server-side.
    sentences = ["The quick brown fox jumps over the lazy dog.",
                 "Please explain the practical trade-offs of inference scheduling.",
                 "A GPU runs many small matrix operations during text generation."]
    return " ".join(rng.choice(sentences) for _ in range(max(1, target_tokens // 11)))


def build_shared_prompt(target_tokens, prefix_ratio, serial, rng):
    if prefix_ratio not in (0, 25, 50, 75):
        raise ValueError("prefix_ratio must be 0, 25, 50 or 75")
    units = max(4, target_tokens // 8)
    shared = units * prefix_ratio // 100
    common = ["Shared inference systems context sentence."] * shared
    unique = [f"Request {serial} unique suffix {rng.randrange(1_000_000)}."]
    unique.extend("Independent scheduling payload sentence." for _ in range(units - shared - 1))
    return " ".join(common + unique)


def make_workload(name, rng):
    if name == "w2":
        return 1024, 32
    if name == "w3":
        return 256, 512
    if name == "w4":
        p = rng.random()
        return ((128,128) if p < .5 else (1024,32) if p < .8 else (256,512))
    if name == "w5":
        return 128, 128
    return 128, 128


def arrival_schedule(workload, mode, *, seed, rate, window_s=None):
    """Prepare all arrivals before any I/O so worker load cannot move deadlines."""
    if not workload:
        raise ValueError("at least one arrival is required")
    if mode == "concurrency":
        if window_s is not None:
            raise ValueError("an arrival window requires --mode poisson or trace")
        return workload, None
    if mode == "poisson":
        rng = random.Random(seed)
        offset = 0.0
        timed = []
        for i, item in enumerate(workload):
            if i:
                offset += rng.expovariate(rate)
            timed.append(dict(item, arrival_offset_ns=round(offset * 1e9)))
        workload = timed
        if window_s is None:
            window_s = workload[-1]["arrival_offset_ns"] / 1e9 + 1 / rate
    offsets = [item.get("arrival_offset_ns") for item in workload]
    if any(type(t) is not int or t < 0 for t in offsets) or offsets != sorted(offsets):
        raise ValueError("arrival_offset_ns must be nonnegative integers in nondecreasing order")
    if type(window_s) not in (int, float) or not math.isfinite(window_s) or window_s <= offsets[-1] / 1e9:
        raise ValueError("arrival_window_s must be finite and greater than the last planned offset")
    return workload, window_s


async def send(client, url, model, serial, prompt, max_tokens, seed, ttft_slo_ms, itl_slo_ms, *,
               planned_t=None, timeout=None, semaphore=None):
    """Timestamp visible SSE events. The open-loop deadline includes client-side queueing."""
    queued_t = time.perf_counter()
    sent_t = None
    visible = []
    total_chars = 0
    status = reason = error = request_id = None
    timed_out = False

    async def exchange():
        nonlocal sent_t, status, reason, error, request_id, total_chars
        async with semaphore if semaphore is not None else nullcontext():
            # A busy event loop can resume the waiter before delivering the
            # wait_for cancellation. Do not send work that already expired.
            admitted = time.perf_counter()
            if planned_t is not None and timeout is not None and admitted >= planned_t + timeout:
                raise asyncio.TimeoutError
            sent_t = admitted
            body = {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0,
                    "seed": seed, "stream": True}
            async with client.stream("POST", url, json=body) as resp:
                status = resp.status_code
                if status != 200:
                    error = (await resp.aread()).decode("utf8")[:500]
                    return
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    data = json.loads(raw)
                    if "error" in data:
                        error = str(data["error"])
                        break
                    request_id = data.get("id", request_id)
                    choice = data["choices"][0]
                    if not isinstance(choice["text"], str):
                        raise TypeError("SSE text must be a string")
                    if choice["text"]:
                        visible.append(time.perf_counter())
                        total_chars += len(choice["text"])
                    if choice.get("finish_reason"):
                        reason = choice["finish_reason"]
                else:
                    # The completions endpoint sends a final [DONE] frame.
                    # A clean HTTP EOF after a partial SSE stream is still a failure.
                    error = "stream ended before [DONE]"

    try:
        if timeout is not None and planned_t is not None:
            remaining = timeout - (queued_t - planned_t)
            if remaining <= 0:
                raise asyncio.TimeoutError
            await asyncio.wait_for(exchange(), remaining)
        else:
            await exchange()
    except (asyncio.TimeoutError, httpx.TimeoutException) as ex:
        timed_out = True
        error = repr(ex)
    except Exception as ex:  # noqa: BLE001 - retain failures in the offered load
        error = repr(ex)

    end = time.perf_counter()
    if planned_t is not None and timeout is not None and end > planned_t + timeout:
        timed_out = True
        error = error or "arrival-to-finish timeout"
    # Closed-loop arrivals are defined by semaphore admission.
    if planned_t is None:
        planned_t = queued_t = sent_t if sent_t is not None else queued_t
    gaps = [(b - a) * 1000 for a, b in pairwise(visible)]
    ttft = (visible[0] - sent_t) * 1000 if visible else None
    e2e_ttft = (visible[0] - planned_t) * 1000 if visible else None
    completed = status == 200 and reason in ("stop", "length") and error is None
    stream_ok = completed and bool(visible) and all(gap <= itl_slo_ms for gap in gaps)
    mean_gap = (visible[-1] - visible[0]) * 1000 / len(gaps) if gaps else None
    return {
        "serial": serial, "status": status, "completed": completed, "finish_reason": reason,
        "server_request_id": request_id, "error": error, "timed_out": timed_out,
        "planned_t": planned_t, "queued_t": queued_t, "sent_t": sent_t, "end_t": end,
        "first_visible_t": visible[0] if visible else None,
        "arrival_lag_ms": max(0.0, (queued_t - planned_t) * 1000),
        "client_queue_ms": ((sent_t if sent_t is not None else end) - queued_t) * 1000,
        "arrival_to_finish_ms": (end - planned_t) * 1000,
        "e2e_ms": (end - sent_t) * 1000 if sent_t is not None else None,
        "ttft_ms": ttft, "e2e_ttft_ms": e2e_ttft, "itl_ms": gaps, "sse_max_gap_ms": max(gaps, default=None),
        "sse_mean_gap_ms": mean_gap, "tpot_ms": mean_gap,  # legacy alias
        "sse_text_events": len(visible), "text_chars": total_chars, "max_tokens_requested": max_tokens,
        "ttft_slo_ms": ttft_slo_ms, "itl_slo_ms": itl_slo_ms,
        "slo_pass": stream_ok and ttft <= ttft_slo_ms,
        "e2e_slo_pass": stream_ok and e2e_ttft <= ttft_slo_ms,
    }


def _slo_limits(item, args):
    short = item.get("slo_class") == "short"
    ttft = args.short_ttft_slo_ms if short and args.short_ttft_slo_ms is not None else args.ttft_slo_ms
    gap = args.short_itl_slo_ms if short and args.short_itl_slo_ms is not None else args.itl_slo_ms
    limits = (item.get("ttft_slo_ms", ttft), item.get("itl_slo_ms", gap))
    if not all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in limits):
        raise ValueError("SLO limits must be finite positive numbers")
    return limits


async def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    source = Path(args.workload_trace) if args.workload_trace else None
    workload = build_or_load_workload(
        workload=args.workload, requests=args.requests, max_output_tokens=args.max_output_tokens, seed=args.seed,
        input_path=source, output_path=None, trace_identity=args.trace_identity, prefix_ratio=args.prefix_ratio,
    )
    window_s = args.arrival_window_s
    if args.mode == "trace" and source is not None and window_s is None:
        window_s = json.loads(source.read_text(encoding="utf8")).get("arrival_window_s")
    for i, item in enumerate(workload):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise TypeError("every request requires a prompt")
        if "max_output_tokens" not in item:
            item["max_output_tokens"] = item.get("max_new_tokens", args.max_output_tokens)
        item.setdefault("seed", args.seed + i)
        _slo_limits(item, args)
    workload, window_s = arrival_schedule(workload, args.mode, seed=args.seed, rate=args.rate, window_s=window_s)
    if args.save_workload_trace:
        save_workload_trace(Path(args.save_workload_trace), args.trace_identity, workload, arrival_window_s=window_s)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "args": vars(args),
        "timing": "client monotonic seconds; TTFT starts at send, e2e_ttft starts at planned arrival",
        "arrival_window_s": window_s, "seed": args.seed, "trace_identity": args.trace_identity,
    }
    (out / "client_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
    warmup_workload = build_or_load_workload(
        workload=args.workload, requests=args.warmup_requests, max_output_tokens=args.max_output_tokens,
        seed=args.seed + 1, input_path=None, output_path=None, trace_identity=f"{args.trace_identity}-warmup",
        prefix_ratio=args.prefix_ratio,
    ) if args.warmup_requests else []
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout)) as client:
        async def send_item(item, serial, planned_t=None):
            seed = item.get("seed", args.seed + serial)
            result = await send(
                client, args.url, args.model, serial, item["prompt"], item["max_output_tokens"],
                seed, *_slo_limits(item, args), planned_t=planned_t, timeout=args.timeout, semaphore=sem,
            )
            result.update(slo_class=item.get("slo_class", "unclassified"), seed=seed,
                          arrival_offset_ns=item.get("arrival_offset_ns"), request_id=item.get("request_id", serial))
            return result

        warmup_results = await asyncio.gather(*(
            send_item(item, -(index + 1)) for index, item in enumerate(warmup_workload)
        ))
        started = time.perf_counter()
        tasks = []
        for i, item in enumerate(workload):
            planned = None
            if window_s is not None:
                planned = started + item["arrival_offset_ns"] / 1e9
                delay = planned - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(send_item(item, i, planned)))
        results = await asyncio.gather(*tasks)
        elapsed = time.perf_counter() - started

    with (out / "client_requests.jsonl").open("w", encoding="utf8") as f:
        for result in results:
            f.write(json.dumps(result) + "\n")
    summary = summarize_requests(
        results, elapsed, warmup_results=warmup_results, bootstrap_resamples=args.bootstrap_resamples,
        seed=args.seed, arrival_window_s=window_s,
    )
    summary["caveat"] = (
        "Client ITL/TPOT use visible SSE events. Use engine requests.jsonl for actual token timing. "
        "Arrival goodput counts completed, in-SLO arrivals over the fixed window, including client queue delay. "
        "A single text event requires TTFT only. Empty output cannot pass. Wall rates include the full "
        "arrival window and drain. Observed seconds stop when the last request finishes."
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary, indent=2))


def main(argv=None):
    p = argparse.ArgumentParser(prog="flexengine benchmark replay")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    p.add_argument("--model", default="Qwen/Qwen3-4B")
    p.add_argument("--mode", choices=["concurrency", "poisson", "trace"], default="concurrency")
    p.add_argument("--workload", choices=["w1", "w2", "w3", "w4", "w5"], default="w1")
    p.add_argument("--prefix-ratio", type=int, choices=[0, 25, 50, 75], default=0)
    p.add_argument("--requests", type=int, default=24)
    p.add_argument("--warmup-requests", type=int, default=0)
    p.add_argument("--bootstrap-resamples", type=int, default=2_000)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--rate", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--trace-identity", default="default-trace")
    p.add_argument("--workload-trace", default=None)
    p.add_argument("--save-workload-trace", default=None)
    p.add_argument("--max-output-tokens", type=int, default=128)
    p.add_argument("--ttft-slo-ms", type=float, default=2000)
    p.add_argument("--itl-slo-ms", type=float, default=200)
    p.add_argument("--short-ttft-slo-ms", type=float, help="Optional TTFT threshold for the short input class")
    p.add_argument("--short-itl-slo-ms", type=float, help="Optional visible SSE gap limit for short inputs")
    p.add_argument("--arrival-window-s", type=float, help="Open-loop offered-load window, excluding final drain")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--output", default="results/latest")
    args = p.parse_args(argv)
    if args.mode == "trace" and not args.workload_trace:
        p.error("--mode trace requires --workload-trace with arrival_offset_ns")
    if not all(math.isfinite(v) and v > 0 for v in (args.requests, args.concurrency, args.rate, args.timeout)):
        p.error("requests, concurrency, rate, timeout must be positive")
    try:
        validate_sample_counts(args.warmup_requests, args.requests, args.bootstrap_resamples)
    except ValueError as error:
        p.error(str(error))
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
