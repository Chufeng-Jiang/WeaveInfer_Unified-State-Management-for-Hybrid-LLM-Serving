"""Join FlexEngine diagnostics to measured HTTP request IDs, excluding warmups.

All rates except explicitly named percentages are fractions. Null means the
measurement was unavailable. A CUDA graph replay is not a kernel count.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import fmean

from flexengine.research.benchmark.statistics import percentile

_COUNTERS = ("offloads", "restores", "prefetches", "prefetch_hits", "prefetch_waits",
             "cancelled_prefetches", "h2d_bytes", "d2h_bytes")


def _rows(path):
    if path.is_file():
        with path.open(encoding="utf8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def _metadata(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def _count(value):
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError(f"invalid count: {value!r}")
    return value


def _duration(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid duration: {value!r}")
    return value


def _requests(path, wanted):
    seen = set()
    hits = reused = saved = preemptions = replayed = recoveries = 0
    delays = []
    for req in _rows(path):
        key = req["request_id"]
        if key not in wanted:
            continue
        if key in seen:
            raise ValueError("duplicate measured server request ID")
        seen.add(key)
        hit = req.get("prefix_cache_hit")
        hits = hits + hit if hits is not None and isinstance(hit, bool) else None
        n = _count(req.get("preemptions"))
        tokens = _count(req.get("saved_prefill_tokens"))
        replay = _count(req.get("replayed_tokens"))
        # Old traces accumulate tokens on every readmission. Once preempted,
        # we cannot reconstruct the unique prefix length from that sum.
        unique = _count(req.get("effective_reused_tokens", tokens if n == 0 or tokens == 0 else None))
        reused = reused + unique if reused is not None and unique is not None else None
        saved = saved + tokens if saved is not None and tokens is not None else None
        preemptions = preemptions + n if preemptions is not None and n is not None else None
        replayed = replayed + replay if replayed is not None and replay is not None else None
        events = req.get("preemption_recovery_ms")
        if events is not None:
            if not isinstance(events, list) or (n is not None and len(events) > n):
                raise ValueError("invalid preemption recovery samples")
            delays.extend(_duration(ms) for ms in events)
            recoveries += 1
    count = len(seen)
    return {
        "matched_requests": count,
        "prefix_cache_hit_rate": hits / count if count and hits is not None else None,
        "effective_reused_tokens": reused if count else None,
        "saved_prefill_tokens": saved if count else None,
        "preemptions": preemptions if count else None,
        "replayed_tokens": replayed if count else None,
        "preemption_recovery_n": len(delays) if recoveries else None,
        "preemption_recovery_mean_ms": fmean(delays) if delays else None,
        **{f"preemption_recovery_p{q}_ms": percentile(delays, q) for q in (50, 95, 99)},
    }


def _cold(record):
    return (record.get("checkpoints") or {}).get("cold")


def _steps(path, wanted, health, metadata):
    # Stream potentially hundreds of thousands of steps. Only retain counters
    # and the previous snapshot for differencing cumulative transfer metrics.
    total = (metadata.get("gpu_total_bytes") or (health.get("cost_model") or {}).get("gpu_total_bytes"))
    graph_disabled = (metadata.get("config") or {}).get("cuda_graph") is False
    missing = mixed = measured = launches = graphs = 0
    predicted = p50 = misses = 0
    error = error50 = 0.0
    allocated = reserved = previous = None
    cold_counts = {key: 0 for key in _COUNTERS}
    for step in _rows(path):
        before, previous = previous, step
        ids = step.get("request_ids")
        if not ids:
            missing += 1
            continue
        if not isinstance(ids, list) or len(ids) != step.get("batch_size", len(ids)):
            raise ValueError("invalid step request IDs")
        if wanted.isdisjoint(ids):
            continue
        if not wanted.issuperset(ids):
            mixed += 1
            continue
        measured += 1
        actual = step.get("gpu_ms")
        if actual is None:
            actual = step.get("model_ms")
        if actual is not None:
            actual = _duration(actual)
            if step.get("predicted_ms") is not None:
                diff = _duration(step["predicted_ms"]) - actual
                error += abs(diff)
                misses += diff < 0
                predicted += 1
            if step.get("predicted_p50_ms") is not None:
                error50 += abs(_duration(step["predicted_p50_ms"]) - actual)
                p50 += 1
        total = total or (step.get("cost_model") or {}).get("gpu_total_bytes")
        # cuda_max_allocated_bytes includes model loading and warmup peaks.
        if step.get("cuda_allocated_bytes") is not None:
            allocated = max(allocated or 0, _count(step["cuda_allocated_bytes"]))
        if step.get("cuda_reserved_bytes") is not None:
            reserved = max(reserved or 0, _count(step["cuda_reserved_bytes"]))
        replay = _count((step.get("cuda_graph_delta") or {}).get("replays", 0 if graph_disabled else None))
        graphs = graphs + replay if graphs is not None and replay is not None else None
        count = _count(step.get("kernel_launch_count"))
        launches = launches + count if launches is not None and count is not None else None

        cold = _cold(step) or {}
        old = _cold(before) if before else None
        start = before is None and step.get("step") == 1
        adjacent = before is not None and (step.get("step") is None or before.get("step") == step["step"] - 1)
        for key in list(cold_counts):
            current = _count(cold.get(key))
            prior = 0 if start else _count((old or {}).get(key)) if adjacent else None
            if current is None or prior is None or current < prior:
                del cold_counts[key]
            else:
                cold_counts[key] += current - prior

    if measured:
        scope = "partial" if missing or mixed else "measured"
    elif missing:
        scope = "missing_request_ids"
    elif mixed:
        scope = "mixed_only"
    else:
        scope = "unavailable"
    return {
        "step_scope": scope, "steps": measured or None, "steps_missing_ids": missing, "steps_mixed": mixed,
        "prediction_n": predicted, "prediction_mae_ms": error / predicted if predicted else None,
        "underestimate_pct": 100 * misses / predicted if predicted else None,
        "predicted_p50_mae_ms": error50 / p50 if p50 else None,
        "gpu_total_bytes": total, "gpu_peak_sampled_allocated_bytes": allocated,
        "gpu_peak_sampled_reserved_bytes": reserved,
        "gpu_memory_utilization": allocated / total if allocated is not None and total else None,
        "kernel_launch_count": launches if measured else None,
        "graph_replays": graphs if measured else None,
        "cold_measured": (cold_counts or None) if measured else None,
    }


def collect(root: Path, *, client_round: Path | None = None) -> dict:
    """Audit one server lifetime. The cold snapshot includes warmup, unlike cold_measured."""
    root = Path(root)
    trace = root / "trace"
    health = _metadata(root / "health.json")
    metadata = _metadata(trace / "run_metadata.json")
    wanted = set()
    clients = 0
    files = [client_round / "requests.jsonl"] if client_round else (root / "client").glob("r[0-9]*/requests.jsonl")
    for path in files:
        for row in _rows(path):
            clients += 1
            key = row.get("server_request_id")
            if not key:
                continue
            if key in wanted:
                raise ValueError("duplicate measured client request ID")
            wanted.add(key)
    requests = _requests(trace / "requests.jsonl", wanted)
    hybrid = health.get("hybrid_state") is not None or health.get("checkpoints") is not None
    return {
        "client_requests": clients, "client_ids": len(wanted), **requests,
        "state_cache_hit_rate": requests["prefix_cache_hit_rate"] if hybrid else None,
        "cold": _cold(health),
        **_steps(trace / "steps.jsonl", wanted, health, metadata),
    }
