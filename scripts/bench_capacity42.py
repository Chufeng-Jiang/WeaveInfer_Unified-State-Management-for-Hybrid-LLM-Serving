"""Single-GPU sustained HTTP throughput and separate SLO probes for FlexEngine 4.x.

PYTHONPATH=src python scripts/bench_capacity42.py --model Qwen/Qwen3.5-4B --output results/cap-4b
Append --rates 128 20 24 28 32 --probe-requests 160 --probes-once for short
probes after the first saturation trial. Use --rates 24 for an isolated SLO run.

The first rate restarts the server each round. Additional rates share that
round's warm server. Every rate drains before the next test. The main metric
is generated tokens / sum(max(offered window, elapsed including drain)).
At intentional overload SLO statistics describe queuing under overload only.
The trimmed diagnostic counts completed requests' actual generated tokens by
client completion time. It cannot resolve individual server emission times.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from contextlib import contextmanager
from pathlib import Path

from flexengine import __version__
from flexengine.models.revisions import MODEL_REVISIONS
from flexengine.research.benchmark.production import canonical_json, run_case, verify_requests
from flexengine.research.benchmark.production_http import summarize
from flexengine.research.benchmark.production_workload import Case, make_tokenizer
from flexengine.research.experiments.managed import server


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hub", type=Path, help="Local Hugging Face hub cache")
    parser.add_argument("--rates", type=float, nargs="+", default=[128.0], help="Burst arrival rates, in order")
    parser.add_argument("--saturation-rate", type=float, default=128.0, help="Label this offered rate as overload")
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--probe-requests", type=int, help="Requests at each additional rate")
    parser.add_argument("--probes-once", action="store_true", help="Run additional rates with server 1 only")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--input-length", type=int, default=128)
    parser.add_argument("--output-length", type=int, default=32)
    parser.add_argument("--prefix-share", type=int, default=50)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose an unused result directory")
    if (min(args.requests, args.rounds, args.concurrency, args.input_length, args.output_length) < 1
            or min(args.warmup, args.seed) < 0 or (args.probe_requests is not None and args.probe_requests < 1)):
        parser.error("Invalid load parameters")
    if len(set(args.rates)) != len(args.rates) or not all(
        math.isfinite(r) and r > 0 for r in [*args.rates, args.saturation_rate]
    ):
        parser.error("Provide distinct positive finite rates")
    if args.saturation_rate in args.rates[1:]:
        parser.error("Put the saturation target first so it runs with a fresh server")
    return args


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def completion_window(rows, wall_s, concurrency):
    """Trim both ends and bound by fill/drain. Count completions in [start, end)."""
    if len(rows) <= concurrency or any(not row["completed"] or row["token_source"] != "engine" for row in rows):
        return None
    completed = []
    dispatched = []
    for row in rows:
        planned = row["arrival_offset_ns"] / 1e9
        sent = planned + row["client_queue_ms"] / 1000
        done = planned + row["latency_ms"] / 1000
        if not (0 <= planned <= sent <= done <= wall_s + 1e-6):
            raise ValueError("Invalid request timeline")
        dispatched.append(sent)
        completed.append((done, row["output_tokens"]))
    start = max(wall_s * 0.1, sorted(completed)[concurrency - 1][0])
    end = min(wall_s * 0.9, max(dispatched))
    if end <= start:
        return None
    bins = [{"start_s": start + i, "end_s": min(start + i + 1, end), "requests": 0, "tokens": 0}
            for i in range(math.ceil(end - start))]
    for done, count in completed:
        if start <= done < end:
            interval = bins[int(done - start)]
            interval["tokens"] += count
            interval["requests"] += 1
    tokens = sum(b["tokens"] for b in bins)
    for b in bins:
        b["tok_s"] = b["tokens"] / (b["end_s"] - b["start_s"])
    return {"start_s": start, "end_s": end, "duration_s": end - start, "tokens": tokens,
            "tok_s": tokens / (end - start), "bins": bins}


def summarize_rate(trials, rows, rate, target):
    """Pool actual timings. Shorter windows count proportionally, never as whole seconds."""
    result = summarize(rows, sum(t["wall_s"] for t in trials), sum(t["arrival_window_s"] for t in trials))
    windows = [t["completion_window"] for t in trials]
    valid = all(windows)
    tokens = sum(w["tokens"] for w in windows) if valid else None
    seconds = sum(w["duration_s"] for w in windows) if valid else None
    return {**result, "rate": rate, "mode": "saturation_target" if rate == target else "slo_probe",
            "rounds": len(trials), "requests_per_round": trials[0]["requests"],
            "workload_sha256": digest([t["workload_sha256"] for t in trials]),
            "steady_tokens": tokens, "steady_s": seconds, "steady_tok_s": tokens / seconds if seconds else None,
            "eligible": not result["failures"] and bool(result["output_tokens"]),
            "drain_s": result["wall_s"] - result["arrival_window_s"],
            "independent_primary": all(t["primary"] for t in trials)}


def analyze(args, case, runs):
    trials, pooled = [], {rate: [] for rate in args.rates}
    metadata = None
    for n, rate, folder in runs:
        root = args.output / f"server-{n}"
        info = read(root / "server.json")
        env = read(root / "trace/run_metadata.json")
        if (info["version"] != __version__ or info["revision"] != MODEL_REVISIONS[case.model]
                or env["config"]["model"] != case.model or env["config"]["profile_kernels"]):
            raise ValueError("Unexpected server version, weight revision, model or kernel profiling")
        controls = {k: env[k] for k in ("gpu", "driver", "torch", "cuda", "transformers")}
        controls["config"] = {k: v for k, v in env["config"].items() if k != "trace_dir"}
        if metadata is not None and metadata != controls:
            raise ValueError("Server hardware or configuration changed")
        metadata = controls
        stats = read(folder / "summary.json")
        data = read(folder / "workload.json")
        rows = [json.loads(line) for line in (folder / "requests.jsonl").read_text(encoding="utf8").splitlines()]
        primary = rate == args.rates[0]
        expected = args.requests if primary else args.probe_requests or args.requests
        if (digest(data) != stats["workload_sha256"] or rate != stats["rate"] or len(rows) != expected
                or stats["id"] != case.id or len(data["warmup"]) != args.warmup):
            raise ValueError(f"Invalid workload in {folder}")
        verify_requests(rows, data, stats, folder)
        measured = summarize(rows, stats["wall_s"], data["arrival_window_s"])
        if any(stats[k] != v for k, v in measured.items()):
            raise ValueError(f"Invalid metrics in {folder}")
        if any(row["completed"] and row["token_source"] != "engine" for row in rows):
            raise ValueError("Missing server token counts")
        window = completion_window(rows, stats["wall_s"], case.concurrency)
        trials.append({**stats, "server_round": n, "primary": primary,
                       "mode": "saturation_target" if rate == args.saturation_rate else "slo_probe",
                       "directory": str(folder.relative_to(args.output)),
                       "steady_tok_s": window["tok_s"] if window else None, "completion_window": window})
        pooled[rate].extend(rows)

    summary = []
    for rate in args.rates:
        group = [t for t in trials if t["rate"] == rate]
        expected = 1 if args.probes_once and rate != args.rates[0] else args.rounds
        if [t["server_round"] for t in group] != list(range(1, expected + 1)):
            raise ValueError("Missing or duplicate server round")
        summary.append(summarize_rate(group, pooled[rate], rate, args.saturation_rate))
    return {**metadata, "version": __version__, "model": case.model, "revision": MODEL_REVISIONS[case.model],
            "case": case.id, "seed": args.seed, "rates": args.rates, "warmup": args.warmup,
            "ttft_slo_ms": 2000, "itl_slo_ms": 200, "summary": summary, "trials": trials}


def run(args):
    case = Case(args.model, "flexengine", args.concurrency, args.input_length, args.output_length,
                args.prefix_share, "burst", "low")
    model_path = None
    if args.hub:
        model_path = args.hub / ("models--" + args.model.replace("/", "--")) / "snapshots" / MODEL_REVISIONS[args.model]
        if not (model_path / "config.json").is_file():
            raise FileNotFoundError(model_path)
    tokenizer = make_tokenizer(case.model, model_path)
    args.output.mkdir(parents=True)
    runs = []

    @contextmanager
    def lifetime(n, client):
        destination = args.output / f"server-{n}"
        with server(case, destination, case.kv_blocks, model_path=model_path, port=args.port) as url:
            endpoint, trace = url + "/v1/completions", destination / "trace"
            print(f"START server={n} {case.model} {__version__} rate={args.rates[0]}", flush=True)
            yield endpoint, trace
            runs.append((n, args.rates[0], client))
            if n > 1 and args.probes_once:
                return
            count = args.probe_requests or args.requests
            for i, rate in enumerate(args.rates[1:], 1):
                # Distinct prompts keep one probe from reusing another probe's exact text.
                seed = args.seed + 2 * max(args.requests, count, args.warmup) * (i * args.rounds + n - 1)
                extra = destination / f"probe-{i}"
                print(f"PROBE server={n} rate={rate} requests={count}", flush=True)
                report = run_case(case, output=extra, requests=count, repeats=1, warmup=args.warmup,
                                  rate=rate, seed=seed, smoke=True, tokenizer=tokenizer, url=endpoint,
                                  engine_trace=trace)
                print(f"PROBE_DONE rate={rate} output_tok_s={report['output_tok_s']} "
                      f"slo_pct={report['slo_pct']}", flush=True)
                runs.append((n, rate, extra / "r1"))

    run_case(case, output=args.output / "client", requests=args.requests, repeats=args.rounds,
             warmup=args.warmup, seed=args.seed, rate=args.rates[0], tokenizer=tokenizer,
             smoke=args.rounds < 3 or args.requests < 1000, round_context=lifetime)
    report = analyze(args, case, runs)
    with (args.output / "summary.json").open("x", encoding="utf8") as out:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for record in report["summary"]:
        print(json.dumps(record, allow_nan=False), flush=True)
    return int(any(not record["eligible"] for record in report["summary"]))


if __name__ == "__main__":
    raise SystemExit(run(parse_args()))
