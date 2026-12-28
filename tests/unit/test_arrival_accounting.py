"""Deterministic schedule, streaming and client admission accounting."""
import asyncio
import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from flexengine.research.benchmark import runner
from flexengine.research.benchmark.statistics import summarize_requests


def _events(texts):
    messages = [{"id": "server-id", "choices": [{"text": text}]} for text in texts]
    messages.append({"id": "server-id", "choices": [{"text": "", "finish_reason": "stop"}]})
    return "".join(f"data: {json.dumps(m)}\n\n" for m in messages) + "data: [DONE]\n\n"


def test_queue_time_included_in_arrival_slo_only(monkeypatch):
    # 5 ms generator lag, 200 ms semaphore wait, 10 ms network TTFT.
    times = iter([10.005, 10.205, 10.215, 10.220])
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter=lambda: next(times)))

    async def request():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text=_events(["", "many tokens"])))
        async with httpx.AsyncClient(transport=transport) as client:
            return await runner.send(client, "https://test", "model", 0, "prompt", 8, 42, 100, 80, planned_t=10)

    row = asyncio.run(request())
    assert row["server_request_id"] == "server-id"
    assert row["arrival_lag_ms"] == pytest.approx(5.0)
    assert row["client_queue_ms"] == pytest.approx(200.0)
    assert row["ttft_ms"] == pytest.approx(10.0)
    assert row["e2e_ttft_ms"] == pytest.approx(215.0)
    assert row["slo_pass"] and not row["e2e_slo_pass"]
    assert row["sse_text_events"] == 1 and row["tpot_ms"] is None and not row["itl_ms"]


def test_rejection_timeout_and_sse_failure_count_as_offered():
    async def run():
        transport = httpx.MockTransport(lambda req: httpx.Response(429, text="busy"))
        async with httpx.AsyncClient(transport=transport) as client:
            args = (client, "https://test", "model", 0, "prompt", 8, 42, 100, 50)
            reject = await runner.send(*args)
            timeout = await runner.send(*args, planned_t=runner.time.perf_counter() - 1, timeout=0.01)
            return reject, timeout

    reject, timeout = asyncio.run(run())
    assert timeout["timed_out"] and timeout["sent_t"] is None
    good = {"slo_class": "short", "slo_pass": True, "completed": True, "e2e_ms": 40,
            "sse_text_events": 1, "ttft_ms": 30, "status": 200, "e2e_slo_pass": True}
    slow = {**good, "sse_text_events": 3, "itl_ms": [20, 180], "slo_pass": False, "e2e_slo_pass": False}
    summary = summarize_requests(
        [good, slow, dict(reject, slo_class="long"), dict(timeout, slo_class="long")],
        elapsed=5, arrival_window_s=2, warmup_results=[good], bootstrap_resamples=5,
    )
    assert summary["drain_seconds"] == 3
    assert summary["e2e_slo_pass_count"] == 1
    assert summary["e2e_slo_pass_rate"] == 0.25
    assert summary["arrival_goodput_requests_per_sec"] == 0.5
    assert summary["e2e_goodput_requests_per_sec"] == 0.2
    assert summary["by_slo_class"]["short"]["e2e_slo_pass_rate"] == 0.5
    assert summary["by_slo_class"]["long"]["rejected_requests"] == 1
    assert summary["by_slo_class"]["long"]["timed_out_requests"] == 1
    assert summary["request_max_sse_gap_p99_ms"] == 180
    assert summary["single_event_requests"] == 1


@pytest.mark.parametrize("offsets", [[-1], [3, 2], [None], [1.5], [1_000_000_000]])
def test_bad_arrivals_are_rejected_before_replay(offsets):
    rows = [{"arrival_offset_ns": value} for value in offsets]
    with pytest.raises(ValueError):
        runner.arrival_schedule(rows, "trace", seed=42, rate=1.0, window_s=1.0)


def test_poisson_trace_replays_arrivals_with_changed_seed(tmp_path, monkeypatch):
    path = tmp_path / "requests.json"
    posted = []
    client_class = httpx.AsyncClient

    def handle(request):
        posted.append(json.loads(request.content))
        return httpx.Response(200, text=_events(["h", "ello"]))

    def fake_client(**kwargs):
        return client_class(**kwargs, transport=httpx.MockTransport(handle))

    monkeypatch.setattr(runner.httpx, "AsyncClient", fake_client)
    for mode, seed in (("poisson", 42), ("trace", 99)):
        option = "--save-workload-trace" if mode == "poisson" else "--workload-trace"
        monkeypatch.setattr(sys, "argv", [
            "benchmark", "--mode", mode, "--requests", "3", "--seed", str(seed), "--workload", "w4",
            "--concurrency", "1", "--rate", "1000", "--short-ttft-slo-ms", "500", "--short-itl-slo-ms", "80",
            "--arrival-window-s", "1", option, str(path), "--output", str(tmp_path / mode),
        ])
        runner.main()
    trace = json.loads(path.read_text())
    assert trace["arrival_window_s"] == 1.0
    assert posted[:3] == posted[3:]
    results = [json.loads(line) for line in (tmp_path / "trace/client_requests.jsonl").read_text().splitlines()]
    for item, request in zip(results, trace["requests"]):
        assert item["arrival_offset_ns"] == request["arrival_offset_ns"]
        assert item["ttft_slo_ms"] == (500 if item["slo_class"] == "short" else 2000)
        assert item["sse_text_events"] == 2
        assert "prompt" not in item
