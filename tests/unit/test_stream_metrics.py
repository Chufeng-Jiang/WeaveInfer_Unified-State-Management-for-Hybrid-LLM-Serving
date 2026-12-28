"""Open-loop stream accounting under deterministic SSE events and deadlines."""
import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from flexengine.research.benchmark import runner
from flexengine.research.benchmark.statistics import summarize_requests

DONE = "data: [DONE]\n\n"


def _chunk(text, reason=None):
    data = {"choices": [{"text": text, "finish_reason": reason}]}
    return f"data: {json.dumps(data)}\n\n"


def _send(monkeypatch, payload, times, *, timeout=1.0):
    clock = iter(times)
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    sent = []

    def handle(request):
        sent.append(request)
        return httpx.Response(200, text=payload)

    async def replay():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            return await runner.send(client, "https://test", "model", 0, "prompt", 8, 42, 100, 80,
                                     planned_t=10.0, timeout=timeout)

    return asyncio.run(replay()), sent


def test_empty_single_and_merged_text_events(monkeypatch):
    empty, _ = _send(monkeypatch, _chunk("") + _chunk("", "stop") + DONE, (10, 10, 10.09))
    assert empty["completed"] and not empty["slo_pass"] and not empty["e2e_slo_pass"]
    assert empty["e2e_ttft_ms"] is None and empty["sse_text_events"] == 0
    merged, _ = _send(monkeypatch, _chunk("") + _chunk("two words", "length") + DONE, (10, 10, 10.01, 10.09))
    assert merged["completed"] and merged["e2e_slo_pass"]
    assert merged["sse_text_events"] == 1 and merged["text_chars"] == 9
    assert merged["itl_ms"] == [] and merged["sse_max_gap_ms"] is None and merged["tpot_ms"] is None

    summary = summarize_requests([empty, merged], elapsed=0.09, arrival_window_s=1, bootstrap_resamples=3)
    assert summary["completed_requests"] == 2 and summary["empty_completed_requests"] == 1
    assert summary["single_event_rate"] == 0.5 and summary["single_event_text_chars_p50"] == 9
    assert summary["request_max_sse_gap_p99_ms"] is None
    assert summary["e2e_slo_pass_count"] == 1 and summary["e2e_slo_pass_rate"] == 0.5
    assert summary["arrival_goodput_requests_per_sec"] == summary["e2e_goodput_requests_per_sec"] == 1
    assert summary["drain_seconds"] == 0 and summary["wall_seconds"] == 1
    assert summary["observed_seconds"] == 0.09


@pytest.mark.parametrize("tail", [
    "", _chunk("", "stop"), DONE, _chunk("", "cancelled") + DONE,
    'data: {"error":{"message":"generation failed"}}\n\n' + DONE,
])
def test_partial_text_does_not_make_stream_successful(monkeypatch, tail):
    row, _ = _send(monkeypatch, _chunk("partial") + tail, (10, 10, 10.01, 10.02))
    assert row["sse_text_events"] == 1 and not row["completed"] and not row["e2e_slo_pass"]
    summary = summarize_requests([row], elapsed=0.02, arrival_window_s=1)
    assert summary["failures"] == 1 and summary["arrival_goodput_requests_per_sec"] == 0


def test_malformed_text_event_is_not_visible_output(monkeypatch):
    row, _ = _send(monkeypatch, _chunk(["invalid"], "stop") + DONE, (10, 10, 10.01, 10.02))
    assert not row["completed"] and row["sse_text_events"] == 0 and not row["e2e_slo_pass"]


def test_max_visible_gap_and_drain_after_window(monkeypatch):
    slow, _ = _send(monkeypatch, _chunk("one") + _chunk("") + _chunk("two", "stop") + DONE,
                    (10, 10.001, 10.02, 10.15, 10.16))
    assert slow["completed"] and not slow["e2e_slo_pass"] and slow["sse_max_gap_ms"] == pytest.approx(130)
    good, _ = _send(monkeypatch, _chunk("one") + _chunk("two", "stop") + DONE,
                    (10, 10.001, 10.02, 10.08, 10.13))
    assert good["completed"] and good["e2e_slo_pass"]
    summary = summarize_requests([good, slow], elapsed=0.16, arrival_window_s=0.1, bootstrap_resamples=3)
    assert summary["arrival_goodput_requests_per_sec"] == 10
    assert summary["e2e_goodput_requests_per_sec"] == 6.25
    assert summary["drain_seconds"] == pytest.approx(0.06) and summary["wall_seconds"] == 0.16


def test_admission_after_deadline_never_sends_and_late_completion_fails(monkeypatch):
    payload = _chunk("text", "stop") + DONE
    queued, sent = _send(monkeypatch, payload, (10.05, 10.11, 10.12, 10.13), timeout=0.1)
    assert sent == [] and queued["sent_t"] is None and queued["timed_out"]
    late, sent = _send(monkeypatch, payload, (10, 10.01, 10.03, 10.11), timeout=0.1)
    assert len(sent) == 1 and late["timed_out"] and not late["completed"] and not late["e2e_slo_pass"]
    summary = summarize_requests([queued, late], elapsed=0.12, arrival_window_s=0.1)
    assert summary["timed_out_requests"] == summary["offered_requests"] == 2
    assert summary["e2e_slo_pass_count"] == 0 and summary["goodput_requests_per_sec"] == 0


def test_stale_flags_cannot_convert_failures_or_empty_output_into_goodput():
    old = {"completed": True, "slo_pass": True, "e2e_slo_pass": True, "ttft_ms": 12, "e2e_ms": 20}
    rows = [
        {**old, "completed": False},
        {**old, "sse_text_events": 0, "text_chars": 0},
        {**old, "timed_out": True},
        {**old, "status": 429},
    ]
    summary = summarize_requests(rows, 1, arrival_window_s=1, bootstrap_resamples=3)
    assert summary["slo_pass_rate"] == summary["e2e_slo_pass_rate"] == 0
    assert summary["e2e_slo_pass_count"] == summary["arrival_goodput_requests_per_sec"] == 0


@pytest.mark.parametrize("window", [0, -1, True, float("inf"), float("nan")])
def test_invalid_arrival_window_rejected_for_replay_and_summary(window):
    with pytest.raises(ValueError, match="arrival_window_s"):
        runner.arrival_schedule([{"arrival_offset_ns": 0}], "trace", seed=42, rate=1, window_s=window)
    with pytest.raises(ValueError, match="arrival_window_s"):
        summarize_requests([{}], 1, arrival_window_s=window)


def test_legacy_send_timestamp_cannot_certify_open_loop_slo():
    rows = [{"completed": True, "ttft_ms": 10, "e2e_ms": 20, "slo_pass": True}]
    closed = summarize_requests(rows, 1, bootstrap_resamples=2)
    assert closed["e2e_slo_pass_count"] == 1 and closed["e2e_ttft_p99_ms"] == 10
    arrival = summarize_requests(rows, 1, arrival_window_s=1, bootstrap_resamples=2)
    assert arrival["slo_pass_rate"] == 1 and arrival["e2e_slo_pass_count"] == 0
    assert arrival["e2e_ttft_p99_ms"] is None
