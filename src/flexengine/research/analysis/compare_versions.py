"""Audit and aggregate matched FlexEngine runs. Usage: compare_versions <root>.

Pooled percentiles use measured requests. Prediction errors use GPU steps
after two serial warmups. Wall rates include each arrival window and drain.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from flexengine.research.benchmark.statistics import percentile

VERSIONS = {"v32": "3.2.0", "v33": "3.3.0", "v331": "3.3.1",
            "v332": "3.3.2", "v34": "3.4.0", "v34g": "3.4.0", "v40": "4.0.0", "v40g": "4.0.0",
            "v41": "4.1.0", "v41g": "4.1.0", "v42": "4.2.0", "v42g": "4.2.0"}
VARIANTS = {
    "v42_auto": "auto", "v42g_auto": "auto",
    "v41_auto": "auto", "v41g_auto": "auto",
    "v40_auto": "auto", "v40g_auto": "auto",
    "v332_auto": "auto", "v34_auto": "auto", "v34g_auto": "auto",
    "v32_state_aware": "state_aware", "v33_state_aware": "state_aware", "v33_auto": "auto",
    "v32_decode_first": "decode_first", "v33_decode_first": "decode_first",
    "v331_state_aware": "state_aware", "v331_auto": "auto", "v331_decode_first": "decode_first",
}
# Compare the shared controls. Version-specific tuning knobs and trace paths may differ.
ENGINE = (
    "model", "model_revision", "device", "dtype", "max_model_len", "max_num_seqs", "max_num_batched_tokens",
    "prefill_chunk_size", "max_waiting", "kv_block_size", "kv_num_blocks", "prefix_cache",
    "prefix_cache_max_entries", "hybrid_state_backend", "hybrid_state_slots", "hybrid_cache_budget_mib",
    "checkpoint_policy", "checkpoint_slots", "checkpoint_interval", "cuda_graph", "attention_backend",
    "rmsnorm_backend", "ttft_slo_ms", "itl_slo_ms", "idle_sleep_seconds", "max_output_tokens", "random_seed",
)
CLIENT = (
    "mode", "concurrency", "seed", "timeout", "requests", "max_output_tokens", "ttft_slo_ms", "itl_slo_ms",
    "short_ttft_slo_ms", "short_itl_slo_ms",
)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _number(value, name):
    _check(type(value) in (int, float) and math.isfinite(value) and value >= 0, f"invalid {name}: {value!r}")
    return value


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def _rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _same(record, **expected):
    for key, value in expected.items():
        _check(key in record and record[key] == value, f"{key}: expected {value!r}, got {record.get(key)!r}")


@dataclass
class Run:
    window: float
    drain: float
    requests: int
    passed: int
    tokens: int
    ttft: list[float]
    gaps: list[float]
    errors: list[float]
    p50_errors: list[float]
    queue_ms: list[float]
    after_queue_ms: list[float]
    saved_tokens: int
    ttft_misses: int
    gap_misses: int


def _measured_steps(steps, warmup, health, policy, backend):
    start = warmup["measured_from_step"]
    _check(type(start) is int and 2 <= start < len(steps), "invalid warmup boundary")
    _same(health, steps=len(steps))
    for index, step in enumerate(steps, 1):
        _same(step, step=index, attention=backend, policy=policy)
    idle = [i for i, s in enumerate(steps, 1) if s["running"] == s["waiting"] == 0]
    # The first two returns to idle end the independent serial warmups.
    # Further gaps are part of the offered workload.
    _check(len(idle) >= 3 and idle[1] == start and idle[-1] == len(steps), "warmup or drain mismatch")
    return steps[start:]


def _match_requests(client, server, warmup, trace, args):
    ids = [s["request_id"] for s in server]
    measured = [c["server_request_id"] for c in client]
    n = len(trace)
    _check(len(client) == n and len(server) == n + 2, "client/server request count mismatch")
    _check(len(set(ids)) == len(ids) and all(ids), "missing or duplicate server request ID")
    _check(ids[:2] == warmup["server_request_ids"], "warmup IDs do not match")
    _check(set(measured) == set(ids[2:]), "measured server request IDs do not match")
    by_id = {s["request_id"]: s for s in server}
    for s in server:
        _check(not s["error"] and s["finish_reason"] in ("stop", "length"), "server request failed")
    ttft, gaps, lengths = [], [], [s["prompt_tokens"] for s in server[:2]]
    origin = client[0]["planned_t"] - trace[0]["arrival_offset_ns"] / 1e9
    passed = 0
    for i, (row, item) in enumerate(zip(client, trace)):
        s = by_id[row["server_request_id"]]
        lengths.append(s["prompt_tokens"])
        limit = item.get("max_output_tokens", item.get("max_new_tokens", args["max_output_tokens"]))
        category = item.get("slo_class", "unclassified")
        _same(row, serial=i, status=200, completed=True, finish_reason=s["finish_reason"],
              request_id=item.get("request_id", i), seed=item.get("seed", args["seed"] + i),
              arrival_offset_ns=item["arrival_offset_ns"], max_tokens_requested=limit, slo_class=category)
        _check(not row["error"] and not row["timed_out"], f"request {i} failed")
        _check(0 < s["output_tokens"] <= limit, f"invalid output length for request {i}")
        _check(abs(row["planned_t"] - origin - item["arrival_offset_ns"] / 1e9) < 1e-6, "arrival time drift")
        for key in ("ttft_slo_ms", "itl_slo_ms"):
            short = args.get(f"short_{key}") if category == "short" else None
            _same(row, **{key: item.get(key, short if short is not None else args[key])})
        events = row["sse_text_events"]
        intervals = [_number(t, "SSE gap") for t in row["itl_ms"]]
        _check(type(events) is int and events >= 0 and len(intervals) == max(0, events - 1),
               "inconsistent visible SSE count")
        _same(row, sse_max_gap_ms=max(intervals, default=None))
        if intervals:
            gaps.append(max(intervals))
        if events:
            ttft.append(_number(row["e2e_ttft_ms"], "arrival TTFT"))
            if "first_visible_t" in row:
                actual = (row["first_visible_t"] - row["planned_t"]) * 1000
                _check(math.isclose(actual, ttft[-1], abs_tol=1e-5), "arrival TTFT mismatch")
        else:
            _same(row, e2e_ttft_ms=None)
        ok = (events > 0 and row["e2e_ttft_ms"] <= row["ttft_slo_ms"]
              and max(intervals, default=0) <= row["itl_slo_ms"])
        _same(row, e2e_slo_pass=ok)
        passed += ok
    return ttft, gaps, lengths, passed


def _load(directory, workload):
    trace = workload["requests"]
    n, window, identity = len(trace), workload["arrival_window_s"], workload["trace_identity"]
    variant, model = directory.parent.name, directory.parent.parent.name
    policy = VARIANTS[variant]
    engine = directory / "engine-trace"
    meta = _read(engine / "run_metadata.json")
    config = meta["config"]
    _check(config["model"].split("/")[-1] == model and config["model_revision"], "model or revision mismatch")
    _same(meta, model=config["model"], model_revision=config["model_revision"], trace_identity=identity)
    _same(config, scheduler_policy=policy)
    launch = _read(directory / "server.json")
    version = variant.split("_", 1)[0]
    _same(launch, version=VERSIONS[version])
    if version in ("v34", "v34g", "v40", "v40g", "v41", "v41g", "v42", "v42g"):
        _same(config, cuda_graph=version in ("v34g", "v40g", "v41g", "v42g"), hybrid_kernels=True, selective_lm_head=True,
              batched_decode=True, cost_microbench=True)
    elif version == "v332":
        _same(config, cuda_graph=False, cost_microbench=True, batched_decode=True)
    if version in ("v41", "v41g", "v42", "v42g"):
        _same(config, packed_prefill=True)
    command = launch["command"]
    for option, expected in (("--model", config["model"]), ("--model-revision", config["model_revision"]),
                             ("--policy", policy), ("--attention", config["attention_backend"])):
        index = command.index(option) + 1
        _check(index < len(command) and command[index] == expected, f"server command mismatch: {option}")
    client_meta = _read(directory / "client_metadata.json")
    args = client_meta["args"]
    _same(client_meta, trace_identity=identity, arrival_window_s=window)
    _same(args, model=config["model"], mode="trace", requests=n, warmup_requests=0, trace_identity=identity)

    health = _read(directory / "health.json")
    _same(health, status="ok", fault=None, waiting=0, running=0, requests_total=n + 2, requests_completed=n + 2)
    if health.get("hybrid_state") is not None:
        _same(health["hybrid_state"], active=0, pending=0, leases=0)
    warmup = _read(directory / "warmup.json")
    server = _rows(engine / "requests.jsonl")
    client = _rows(directory / "client_requests.jsonl")
    ttft, gaps, lengths, passed = _match_requests(client, server, warmup, trace, args)
    summary = _read(directory / "summary.json")
    _same(summary, warmup_requests=0, offered_requests=n, completed_requests=n, failures=0,
          arrival_window_s=window, e2e_slo_pass_count=passed)
    drain = _number(summary["drain_seconds"], "drain")
    wall = _number(summary["wall_seconds"], "wall")
    _check(math.isclose(wall, window + drain, abs_tol=1e-6), "inconsistent drain")
    _check(math.isclose(summary["arrival_goodput_requests_per_sec"], passed / window), "inconsistent goodput")

    steps = _measured_steps(_rows(engine / "steps.jsonl"), warmup, health, policy, config["attention_backend"])
    if version in ("v34", "v34g", "v40", "v40g", "v41", "v41g", "v42", "v42g"):
        _check(steps[-1].get("hybrid_kernel_steps", 0) > 0, "hybrid kernels unused")
        if version in ("v34g", "v40g", "v41g", "v42g"):
            _check(any((s.get("cuda_graph_delta") or {}).get("replays", 0) for s in steps), "no measured graph replay")
    errors, p50_errors = [], []
    for step in steps:
        actual = _number(step["gpu_ms"], "gpu_ms")
        errors.append(_number(step["predicted_ms"], "predicted_ms") - actual)
        if version != "v32":
            p50_errors.append(_number(step["predicted_p50_ms"], "predicted_p50_ms") - actual)
        else:
            _check("predicted_p50_ms" not in step, "3.3 data in 3.2 directory")
    tokens = sum(s["output_tokens"] for s in server[2:])
    signature = {
        **{key: config.get(key) for key in ENGINE},
        **{f"client.{key}": args.get(key) for key in CLIENT},
        **{key: meta.get(key) for key in ("gpu", "cuda", "torch", "transformers", "driver")},
        "prompt_tokens": lengths,
    }
    # Only the explicitly labelled graph variant may differ on this control.
    if version in ("v34g", "v40g", "v41g", "v42g"):
        signature["cuda_graph"] = False
    ids = {s["request_id"] for s in server}
    queue = [_number(s["queue_ms"], "queue_ms") for s in server[2:]]
    after_queue = [_number(s["ttft_ms"] - q, "after_queue_ms") for s, q in zip(server[2:], queue)]
    saved = sum(_number(s["saved_prefill_tokens"], "saved_prefill_tokens") for s in server[2:])
    # A single request can violate both targets. Missing visible text fails TTFT.
    late = sum(c["e2e_ttft_ms"] is None or c["e2e_ttft_ms"] > c["ttft_slo_ms"] for c in client)
    stalls = sum((c["sse_max_gap_ms"] or 0) > c["itl_slo_ms"] for c in client)
    return Run(window, drain, n, passed, tokens, ttft, gaps, errors, p50_errors,
               queue, after_queue, saved, late, stalls), signature, ids


def _report(model, variant, runs, **label):
    count = sum(r.requests for r in runs)
    passed = sum(r.passed for r in runs)
    tokens = sum(r.tokens for r in runs)
    window = sum(r.window for r in runs)
    drain = sum(r.drain for r in runs)
    wall = window + drain
    errors = [e for r in runs for e in r.errors]
    p50_errors = [e for r in runs for e in r.p50_errors]
    row = {
        "model": model, "variant": variant, **label, "requests": count, "output_tokens": tokens,
        "wall_s": wall, "drain_s": drain, "output_tok_s": tokens / wall,
        "slo_pass": passed, "slo_pct": 100 * passed / count, "arrival_goodput_rps": passed / window,
        "wall_goodput_rps": passed / wall,
    }
    for key, values in (("e2e_ttft", [t for r in runs for t in r.ttft]),
                        ("sse_max_gap", [g for r in runs for g in r.gaps])):
        row[f"{key}_n"] = len(values)
        for q in (50, 95, 99):
            row[f"{key}_p{q}_ms"] = percentile(values, q)
    row.update(
        ttft_misses=sum(r.ttft_misses for r in runs), sse_gap_misses=sum(r.gap_misses for r in runs),
        queue_mean_ms=statistics.fmean(q for r in runs for q in r.queue_ms),
        scheduled_to_first_token_mean_ms=statistics.fmean(t for r in runs for t in r.after_queue_ms),
        saved_prefill_tokens=sum(r.saved_tokens for r in runs),
        steps=len(errors), prediction="P95" if p50_errors else "3.2",
        prediction_mae_ms=statistics.fmean(map(abs, errors)),
        underestimate_pct=100 * sum(e < 0 for e in errors) / len(errors),
        predicted_p50_mae_ms=statistics.fmean(map(abs, p50_errors)) if p50_errors else None,
    )
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()}


def _write(path, rows):
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(root: Path):
    workload = _read(root / "workload.json")
    window = _number(workload["arrival_window_s"], "arrival_window_s")
    trace = workload["requests"]
    offsets = [r["arrival_offset_ns"] for r in trace]
    _check(workload["trace_identity"] and trace and all(type(t) is int for t in offsets)
           and offsets == sorted(offsets) and 0 <= offsets[0] <= offsets[-1] < window * 1e9, "invalid workload")
    _check(len({r.get("request_id", i) for i, r in enumerate(trace)}) == len(trace), "duplicate workload ID")
    per_run, aggregate = [], []
    signatures, repeats = {}, {}
    groups = defaultdict(list)
    observed_ids = set()
    for directory in sorted(root.glob("*/*/r[0-9]*")):
        if not directory.is_dir():
            continue
        model, variant, repeat = directory.relative_to(root).parts
        _check(variant in VARIANTS and repeat[1:].isdigit(), f"invalid run path {directory}")
        try:
            result, signature, ids = _load(directory, workload)
            _check(observed_ids.isdisjoint(ids), "server request IDs reused across runs")
            observed_ids.update(ids)
            _same(signature, **signatures.setdefault(model, signature))
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{directory}: {exc}") from exc
        groups[model, variant].append((int(repeat[1:]), result))
        per_run.append(_report(model, variant, [result], repeat=repeat))
    _check(groups, f"no version runs in {root}")
    for (model, variant), pairs in groups.items():
        rounds = sorted(i for i, _ in pairs)
        _check(rounds[0] > 0 and len(rounds) == len(set(rounds)), f"invalid rounds for {model}/{variant}")
        _check(rounds == repeats.setdefault(model, rounds), f"unmatched repetitions for {model}/{variant}")
        aggregate.append(_report(model, variant, [result for _, result in pairs], repetitions=len(pairs)))
    _write(root / "per_run.csv", per_run)
    _write(root / "aggregate.csv", aggregate)
    return per_run, aggregate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        rows, groups = compare(args.root)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Validated {len(rows)} runs, {len(groups)} groups in {args.root}/per_run.csv and aggregate.csv")


if __name__ == "__main__":
    main()
