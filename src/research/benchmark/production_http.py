"""OpenAI completion SSE client. Preserve failures and distinguish events from model tokens."""
from __future__ import annotations

import asyncio
import json
import time
from itertools import pairwise
from pathlib import Path

from flexengine.research.benchmark.statistics import percentile


async def exchange(client, body, url, planned, semaphore, timeout, *, serial, offset, ttft_slo, itl_slo):
    import httpx

    row = {
        "serial": serial, "arrival_offset_ns": offset, "seed": body["seed"], "server_request_id": None,
        "status": None, "completed": False, "slo_pass": False, "error": None, "timed_out": False,
        "finish_reason": None, "client_queue_ms": None, "output_tokens": None, "input_tokens": None,
        "token_source": None, "token_itl_ms": None,
    }
    visible = []
    text = []

    async def send():
        async with semaphore:
            row["client_queue_ms"] = (time.perf_counter() - planned) * 1e3
            if row["client_queue_ms"] >= timeout * 1e3:
                raise asyncio.TimeoutError
            async with client.stream("POST", url, json=body) as response:
                row["status"] = response.status_code
                if response.status_code != 200:
                    raise ValueError((await response.aread()).decode(errors="replace")[:500])
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        if row["finish_reason"] not in ("stop", "length"):
                            raise ValueError(f"invalid finish_reason: {row['finish_reason']}")
                        return
                    data = json.loads(raw)
                    if data.get("error"):
                        raise ValueError(str(data["error"])[:500])
                    if request_id := data.get("id") or data.get("req_id"):
                        if row["server_request_id"] not in (None, request_id):
                            raise ValueError("SSE request ID changed")
                        row["server_request_id"] = request_id
                    if usage := data.get("usage"):
                        row.update(input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                                   token_source="usage")
                    if data.get("choices"):
                        choice = data["choices"][0]
                        delta = choice.get("text")
                        if delta:
                            if not isinstance(delta, str):
                                raise ValueError("invalid text delta")
                            visible.append(time.perf_counter())
                            text.append(delta)
                        if choice.get("finish_reason"):
                            row["finish_reason"] = choice["finish_reason"]
                raise ValueError("premature EOF before [DONE]")

    try:
        await asyncio.wait_for(send(), timeout - (time.perf_counter() - planned))
        if time.perf_counter() > planned + timeout:
            raise asyncio.TimeoutError
        row["completed"] = True
    except (asyncio.TimeoutError, httpx.TimeoutException):
        row.update(error="deadline exceeded", timed_out=True)
    except (ValueError, KeyError, IndexError, TypeError, httpx.HTTPError) as exc:
        row["error"] = repr(exc)
    gaps = [(b - a) * 1e3 for a, b in pairwise(visible)]
    ttft = (visible[0] - planned) * 1e3 if visible else None
    row.update(ttft_ms=ttft, sse_gaps_ms=gaps, sse_events=len(visible), text="".join(text),
               latency_ms=(time.perf_counter() - planned) * 1e3,
               slo_pass=row["completed"] and ttft is not None and ttft <= ttft_slo and max(gaps, default=0) <= itl_slo)
    return row


async def replay(case, requests, url, model, timeout, ttft_slo, itl_slo, warmup):
    import httpx

    semaphore = asyncio.Semaphore(case.concurrency)
    async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
        def dispatch(item, planned):
            body = {"model": model, "prompt": item["prompt"], "max_tokens": case.output_length,
                    "temperature": 0.0, "stream": True, "seed": item["seed"]}
            if case.engine in ("vllm", "sglang"):
                body.update(stream_options={"include_usage": True}, add_special_tokens=False)
            return exchange(client, body, url, planned, semaphore, timeout, serial=item["serial"],
                            offset=item["arrival_offset_ns"], ttft_slo=ttft_slo, itl_slo=itl_slo)

        warmed = []
        for item in warmup:
            warmed.append(await dispatch(item, time.perf_counter()))
            if not warmed[-1]["completed"]:
                raise RuntimeError(f"warmup failed: {warmed[-1]['error']}")
        start = time.perf_counter()
        tasks = []
        for item in requests:
            planned = start + item["arrival_offset_ns"] / 1e9
            delay = planned - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(dispatch(item, planned)))
        rows = await asyncio.gather(*tasks)
        return rows, time.perf_counter() - start, warmed


def _lookup(source, wanted):
    # In FlexEngine the worker enqueues 'done' just before appending the
    # terminal trace record. The client can observe DONE first.
    deadline = time.monotonic() + 2.0
    while True:
        index = {}
        try:
            with source.open(encoding="utf8") as stream:
                for line in stream:
                    req = json.loads(line)
                    if req["request_id"] in wanted:
                        if req["request_id"] in index:
                            raise ValueError("duplicate trace ID")
                        index[req["request_id"]] = req
            if len(index) == len(wanted) or time.monotonic() >= deadline:
                return index
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise
        time.sleep(0.02)


def join_tokens(rows, tokenizer, case, engine_trace):
    """Read model-token counts outside the timed window. Never count SSE frames as tokens."""
    index = {}
    if engine_trace is not None:
        source = Path(engine_trace)
        if source.is_dir():
            source /= "requests.jsonl"
        wanted = {r["server_request_id"] for r in rows if r["completed"]}
        if wanted:
            if not all(wanted):
                raise ValueError("missing server request ID")
            index = _lookup(source, wanted)
    seen = set()
    for row in rows:
        row["visible_tokens"] = len(tokenizer.encode(row["text"], add_special_tokens=False))
        if not row["completed"]:
            continue
        key = row["server_request_id"]
        if key is not None and key in seen:
            raise ValueError("reused request ID")
        seen.add(key)
        if engine_trace is not None:
            if key not in index or index[key].get("error") or index[key]["finish_reason"] != row["finish_reason"]:
                raise ValueError(f"server trace missing or mismatched for request {key}")
            src = index[key]
            row.update(token_source="engine", input_tokens=src["prompt_tokens"], output_tokens=src["output_tokens"],
                       token_itl_ms=src["itl_ms"])
            if len(src["itl_ms"]) != src["output_tokens"] - 1:
                raise ValueError("incomplete token ITL trace")
        if row["token_source"] is not None:
            if row["input_tokens"] != case.input_length:
                raise ValueError(f"expected {case.input_length} prompt tokens, server used {row['input_tokens']}")
            if type(row["output_tokens"]) is not int or not 0 <= row["output_tokens"] <= case.output_length:
                raise ValueError(f"invalid server output count: {row['output_tokens']}")


def summarize(rows, wall_s, window_s):
    ok = [r for r in rows if r["completed"]]
    actual = sum(r["output_tokens"] for r in ok) if ok and all(r["output_tokens"] is not None for r in ok) else None
    passed = sum(r["slo_pass"] for r in ok)
    result = {
        "requests": len(rows), "completed": len(ok), "failures": len(rows) - len(ok),
        "timeouts": sum(r["timed_out"] for r in rows), "rejected": sum(r["status"] == 429 for r in rows),
        "empty": sum(not r["sse_events"] for r in ok),
        "slo_pass": passed, "slo_pct": 100 * passed / len(rows), "goodput_rps": passed / wall_s,
        "arrival_goodput_rps": passed / window_s, "wall_s": wall_s, "arrival_window_s": window_s,
        "request_rps": len(ok) / wall_s, "output_tokens": actual,
        "output_tok_s": actual / wall_s if actual is not None else None,
        "visible_tok_s": sum(r["visible_tokens"] for r in ok) / wall_s,
    }
    for metric, values in (
        ("ttft", [r["ttft_ms"] for r in ok if r["ttft_ms"] is not None]),
        ("client_queue", [r["client_queue_ms"] for r in ok if r.get("client_queue_ms") is not None]),
        ("dispatch_ttft", [r["ttft_ms"] - r["client_queue_ms"] for r in ok
                           if r["ttft_ms"] is not None and r.get("client_queue_ms") is not None]),
        ("sse_gap", [t for r in ok for t in r["sse_gaps_ms"]]),
        ("token_itl", [t for r in ok for t in (r["token_itl_ms"] or ())]),
        ("latency", [r["latency_ms"] for r in ok]),
    ):
        result[metric + "_n"] = len(values)
        for rank in (50, 95, 99):
            result[f"{metric}_p{rank}_ms"] = percentile(values, rank)
    return result
