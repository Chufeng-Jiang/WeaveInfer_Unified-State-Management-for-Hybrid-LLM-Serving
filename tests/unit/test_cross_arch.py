"""CPU coverage of the cross-architecture replay and failure handling."""
import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path

import httpx
import pytest

from weaveinfer.research.experiments import cross_arch as cross
from weaveinfer.serving.cli.server import build_parser


def test_default_matrix_replays_one_trace_and_continues(tmp_path, monkeypatch):
    calls = []

    def run_pair(row, port, trace, directory, count):
        assert port == 8080 and count == 6
        calls.append((row["model"], row["policy"], trace))
        if len(calls) == 1:
            raise TimeoutError("startup failed")

    monkeypatch.setattr(cross, "_run_pair", run_pair)
    previous = tmp_path / "summary.csv"
    previous.write_text("old results")
    assert cross.main(["--output", str(tmp_path)]) == 1
    assert previous.read_text() == "old results"
    assert len(calls) == 14
    assert [(m, p) for m, p, _ in calls] == [(m, p) for m in cross.MODELS for p in cross.POLICIES]
    assert len({trace for _, _, trace in calls}) == 1
    trace = calls[0][-1]
    data = json.loads(trace.read_text())
    requests = data["requests"]
    assert len(os.path.commonprefix([r["prompt"] for r in requests]).split()) > 32
    assert [r["slo_class"] for r in requests].count("long") == 3
    assert all(r["max_output_tokens"] == 6 for r in requests)
    offsets = [r["arrival_offset_ns"] for r in requests]
    assert offsets == sorted(offsets) and offsets[-1] < data["arrival_window_s"] * 1e9
    rows = list(csv.DictReader((trace.parent / "summary.csv").read_text().splitlines()))
    assert [r["status"] for r in rows] == ["failed", *(["ok"] * 13)]
    assert "startup failed" in rows[0]["error"]


@pytest.mark.parametrize("model", [cross.MODELS[0], cross.MODELS[-1]])
def test_cross_arch_cli_and_validation(tmp_path, monkeypatch, model):
    root = tmp_path / "report"
    directory = root / model.split("/")[-1] / "state_aware"
    state = {
        "active": 0, "leases": 0, "pending": 0, "backend": "pool", "peak_active": 2,
        "reserved_bytes": 6 * 2**20, "snapshots": 1, "free": 5, "capacity": 6,
    }
    health = {
        "status": "ok", "fault": None, "waiting": 0, "running": 0, "prefix_cache_hits": 3,
        "prefix_saved_tokens": 128, "requests_total": 7, "requests_completed": 7,
        "hybrid_state": None if model in cross.DENSE else state,
    }
    metrics = 'weaveinfer_requests_total 7.0\nweaveinfer_hybrid_state_slots{status="active"} 0\n'
    summary = {
        "offered_requests": 6, "completed_requests": 6, "failures": 0, "status_counts": {"200": 6},
        "e2e_slo_pass_count": 5, "arrival_goodput_requests_per_sec": 5, "e2e_ttft_p99_ms": 624.5,
        "by_slo_class": {"short": {"e2e_slo_pass_count": 3}, "long": {"e2e_slo_pass_count": 2}},
    }
    records = [{"error": None, "finish_reason": "length"}] * 7

    @contextmanager
    def server(command, *, log_path, health_url, env, timeout):
        args = build_parser().parse_args(command[3:])
        assert args.port == 8989 and health_url == "http://127.0.0.1:8989/healthz"
        assert args.policy == "state_aware" and args.model == model and args.attention == "triton"
        assert args.checkpoint_policy == "adaptive" and args.prefix_cache and not args.cuda_graph
        assert args.prefill_chunk_size == args.checkpoint_interval == 32 and args.max_num_seqs == 2
        assert env["WEAVEINFER_TRACE_IDENTITY"] == cross.TRACE_ID
        path = Path(args.trace_dir)
        path.mkdir()
        config = {"model": model, "model_revision": args.model_revision, "scheduler_policy": args.policy}
        (path / "run_metadata.json").write_text(json.dumps({"config": config}))
        (path / "requests.jsonl").write_text("\n".join(map(json.dumps, records)))
        yield

    def fetch(url, timeout):
        kwargs = {"request": httpx.Request("GET", url)}
        if url.endswith("/metrics"):
            return httpx.Response(200, text=metrics, **kwargs)
        data = {"ready": True, "model": model} if url.endswith("/readyz") else health
        return httpx.Response(200, json=data, **kwargs)

    def client(command, **kwargs):
        assert command[command.index("--mode") + 1] == "trace"
        assert command[command.index("--warmup-requests") + 1] == "1"
        assert command[command.index("--workload-trace") + 1] == str(root / "workload.json")
        (directory / "summary.json").write_text(json.dumps(summary))

    monkeypatch.setattr(cross, "running_server", server)
    monkeypatch.setattr(cross.httpx, "get", fetch)
    monkeypatch.setattr(cross.subprocess, "run", client)
    assert cross.main(["--models", model, "--policies", "state_aware", "--port", "8989", "--output", str(root)]) == 0
    [row] = csv.DictReader((root / "summary.csv").read_text().splitlines())
    assert row["slo_pass"] == "5" and row["arrival_goodput_rps"] == "5"
    assert row["peak_active"] == ("" if model in cross.DENSE else "2")
    assert (directory / "metrics.prom").read_text() == metrics

    with pytest.raises(RuntimeError, match="warmup"):
        cross._validate(row, summary, health, metrics, records[1:], 6)
    with pytest.raises(RuntimeError, match="metrics"):
        cross._validate(row, summary, health, "", records, 6)
    with pytest.raises(RuntimeError, match="incomplete"):
        cross._validate(row, {**summary, "failures": 1}, health, metrics, records, 6)
    if model not in cross.DENSE:
        state["active"] = 1
        with pytest.raises(RuntimeError, match="state accounting"):
            cross._validate(row, summary, health, metrics, records, 6)


def test_unified_cli_propagates_matrix_exit_status(monkeypatch):
    import sys

    from weaveinfer.serving.cli import main

    monkeypatch.setattr(sys, "argv", ["weaveinfer"])
    monkeypatch.setattr(cross, "main", lambda: 1)
    with pytest.raises(SystemExit) as failure:
        main(["cross-arch", "--output", "unused"])
    assert failure.value.code == 1
