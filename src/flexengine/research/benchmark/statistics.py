"""Deterministic benchmark summary and confidence-interval helpers."""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Sequence


def percentile(values: Sequence[float], q: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def validate_sample_counts(warmup: int, measured: int, resamples: int) -> None:
    if warmup < 0:
        raise ValueError("warmup requests must be nonnegative")
    if measured <= 0:
        raise ValueError("measured requests must be positive")
    if resamples <= 0:
        raise ValueError("bootstrap resamples must be positive")


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] = statistics.fmean,
    confidence: float = 0.95,
    resamples: int = 2_000,
    seed: int = 42,
) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap requires at least one value")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    if resamples <= 0:
        raise ValueError("resamples must be positive")
    rng = random.Random(seed)
    count = len(values)
    samples = [statistic([values[rng.randrange(count)] for _ in range(count)]) for _ in range(resamples)]
    tail = (1.0 - confidence) * 50.0
    lower = percentile(samples, tail)
    upper = percentile(samples, 100.0 - tail)
    assert lower is not None and upper is not None
    return lower, upper


def _completed(row: dict) -> bool:
    """Check explicit failure signals even when replaying previously exported rows."""
    return bool(row.get("completed") and not row.get("timed_out") and row.get("error") is None
                and row.get("status", 200) == 200 and row.get("finish_reason", "stop") in ("stop", "length"))


def _passes(row: dict, *, arrival: bool) -> bool:
    if not _completed(row) or row.get("sse_text_events") == 0 or row.get("text_chars") == 0:
        return False
    return bool(row.get("e2e_slo_pass" if arrival else "slo_pass"))


def _arrival_stats(rows: list[dict], elapsed: float, window_s: float | None) -> dict:
    """Use all offered arrivals, including rejected, timed out and single-event requests."""
    # A send-relative flag cannot establish an open-loop arrival SLO.
    # Only closed-loop rows may fall back to their legacy send timestamp.
    passed = sum(_passes(row, arrival=window_s is not None or "e2e_slo_pass" in row) for row in rows)
    single = [row for row in rows if row.get("sse_text_events") == 1]
    lengths = [row["text_chars"] for row in single if row.get("text_chars") is not None]
    ttft = [row.get("e2e_ttft_ms", row.get("ttft_ms") if window_s is None else None) for row in rows]
    ttft = [value for value in ttft if value is not None]
    gaps = [max(row["itl_ms"]) for row in rows if row.get("itl_ms")]
    return {
        "offered_requests": len(rows),
        "completed_requests": sum(_completed(row) for row in rows),
        "empty_completed_requests": sum(_completed(row) and row.get("sse_text_events") == 0 for row in rows),
        "rejected_requests": sum(row.get("status") == 429 for row in rows),
        "timed_out_requests": sum(bool(row.get("timed_out")) for row in rows),
        "single_event_requests": len(single),
        "single_event_rate": len(single) / len(rows),
        "single_event_text_chars_p50": percentile(lengths, 50),
        "e2e_slo_pass_count": passed,
        "e2e_slo_pass_rate": passed / len(rows),
        "e2e_goodput_requests_per_sec": passed / elapsed,
        "arrival_goodput_requests_per_sec": passed / window_s if window_s else None,
        "e2e_ttft_p50_ms": percentile(ttft, 50),
        "e2e_ttft_p95_ms": percentile(ttft, 95),
        "e2e_ttft_p99_ms": percentile(ttft, 99),
        "arrival_lag_p99_ms": percentile([r["arrival_lag_ms"] for r in rows if "arrival_lag_ms" in r], 99),
        "client_queue_p99_ms": percentile([r["client_queue_ms"] for r in rows if "client_queue_ms" in r], 99),
        "request_max_sse_gap_p99_ms": percentile(gaps, 99),
    }


def summarize_requests(
    results: list[dict],
    elapsed: float,
    *,
    warmup_results: list[dict] | None = None,
    arrival_window_s: float | None = None,
    bootstrap_resamples: int = 2_000,
    seed: int = 42,
) -> dict:
    if arrival_window_s is not None and (
        type(arrival_window_s) not in (int, float) or not math.isfinite(arrival_window_s) or arrival_window_s <= 0
    ):
        raise ValueError("arrival_window_s must be finite and positive")
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("elapsed time must be finite and positive")
    # Sparse traces may finish before the offered window closes. Include that
    # idle tail in full-window throughput without blocking the client on sleep.
    observed = elapsed
    elapsed = max(elapsed, arrival_window_s or 0.0)
    validate_sample_counts(len(warmup_results or []), len(results), bootstrap_resamples)
    warmup_results = warmup_results or []
    ttft = [item["ttft_ms"] for item in results if item.get("ttft_ms") is not None]
    tpot = [item["tpot_ms"] for item in results if item.get("tpot_ms") is not None]
    e2e = [item["e2e_ms"] for item in results if _completed(item)]
    itls = [value for item in results for value in item.get("itl_ms", [])]
    completed = len(e2e)
    good = sum(_passes(item, arrival=False) for item in results)
    throughput_samples = [1_000.0 / ms for ms in e2e if ms > 0]
    classes = {}
    for row in results:
        classes.setdefault(row.get("slo_class", "unclassified"), []).append(row)
    summary = {
        **_arrival_stats(results, elapsed, arrival_window_s),
        "by_slo_class": {key: _arrival_stats(rows, elapsed, arrival_window_s) for key, rows in classes.items()},
        "arrival_window_s": arrival_window_s,
        "drain_seconds": max(0.0, elapsed - arrival_window_s) if arrival_window_s else None,
        "wall_seconds": elapsed,
        "observed_seconds": observed,
        "warmup_requests": len(warmup_results),
        "failures": len(results) - completed,
        "status_counts": dict(Counter(str(item.get("status")) for item in results)),
        "requests_per_sec": completed / elapsed,
        "goodput_requests_per_sec": good / elapsed,
        "slo_pass_rate": good / len(results),
        "ttft_p50_ms": percentile(ttft, 50),
        "ttft_p95_ms": percentile(ttft, 95),
        "ttft_p99_ms": percentile(ttft, 99),
        "tpot_p50_ms": percentile(tpot, 50),
        "tpot_p95_ms": percentile(tpot, 95),
        "tpot_p99_ms": percentile(tpot, 99),
        "e2e_p95_ms": percentile(e2e, 95),
        "e2e_p99_ms": percentile(e2e, 99),
        "sse_inter_event_p95_ms": percentile(itls, 95),
        "sse_inter_event_p99_ms": percentile(itls, 99),
        "cold_start_ttft_ms": next(
            (item.get("ttft_ms") for item in warmup_results if item.get("ttft_ms") is not None), None
        ),
    }
    if throughput_samples:
        low, high = bootstrap_ci(throughput_samples, confidence=0.95, resamples=bootstrap_resamples, seed=seed)
        summary["request_rate_sample_mean"] = statistics.fmean(throughput_samples)
        summary["request_rate_sample_ci95_low"] = low
        summary["request_rate_sample_ci95_high"] = high
    else:
        summary["request_rate_sample_mean"] = None
        summary["request_rate_sample_ci95_low"] = None
        summary["request_rate_sample_ci95_high"] = None
    return summary
