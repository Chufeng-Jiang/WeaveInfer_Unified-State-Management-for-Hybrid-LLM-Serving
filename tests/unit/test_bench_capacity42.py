"""Verify HTTP capacity windows, rate accounting and independent round lifetimes."""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

from weaveinfer.research.benchmark import production

script = run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "bench_capacity42.py"))
parse_args = script["parse_args"]
window = script["completion_window"]
model = "Qwen/Qwen3.5-4B"


def completion(sent, done, tokens=10):
    return {"completed": True, "token_source": "engine", "output_tokens": tokens,
            "arrival_offset_ns": 0, "client_queue_ms": sent * 1000, "latency_ms": done * 1000}


def test_completion_window_half_open_and_weighted():
    rows = [completion(0, 0.1), completion(0, 0.5), completion(0.1, 1), completion(0.5, 2, 15),
            completion(1, 3.5), completion(2, 6), completion(3.5, 8), completion(6, 9), completion(9, 10)]
    result = window(rows, 10, 2)
    assert result["start_s"] == 1 and result["end_s"] == 9
    assert result["tokens"] == 55
    assert result["tok_s"] == 55 / 8
    assert result["bins"][0]["tokens"] == 10
    assert result["bins"][1]["tokens"] == 15
    assert result["bins"][-1]["tokens"] == 10
    rows[-1]["completed"] = False
    assert window(rows, 10, 2) is None


def test_completion_window_clips_to_ramp_and_last_dispatch():
    rows = [completion(0, 1), completion(0, 2), completion(1.5, 4), completion(3.5, 5)]
    result = window(rows, 5, 2)
    assert result["start_s"] == 2 and result["end_s"] == 3.5
    assert result["bins"][-1]["end_s"] == 3.5
    assert result["tok_s"] == pytest.approx(10 / 1.5)
    assert window(rows[:2], 5, 2) is None
    rows[1]["client_queue_ms"] = 6000
    with pytest.raises(ValueError, match="timeline"):
        window(rows, 5, 2)


@pytest.mark.parametrize("rates", [["-1"], ["nan"], ["24", "128"], ["24", "24"]])
def test_reject_malformed_or_reordered_saturation(tmp_path, rates):
    with pytest.raises(SystemExit):
        parse_args(["--output", str(tmp_path / "data"), "--model", model, "--rates", *rates])


def test_primary_restarts_and_reuses_server_for_probes(tmp_path, monkeypatch):
    """Use the production run_case, trace join and summary on a deterministic fake transport."""
    run = script["run"]
    calls, launches = [], []
    active = []
    tokenizer = SimpleNamespace(encode=lambda text, **kw: [1])
    monkeypatch.setitem(run.__globals__, "make_tokenizer", lambda *a: tokenizer)
    monkeypatch.setattr(production, "prompts", lambda case, tok, count, seed: ["test"] * count)

    @contextmanager
    def server(case, root, blocks, **kwargs):
        assert not active
        launches.append(root)
        trace = root / "trace"
        trace.mkdir(parents=True)
        (root / "server.json").write_text(json.dumps({
            "version": script["__version__"], "revision": script["MODEL_REVISIONS"][model],
        }))
        (trace / "run_metadata.json").write_text(json.dumps({
            "gpu": "test", "cuda": "test", "driver": "test", "torch": "test", "transformers": "test",
            "config": {"model": model, "profile_kernels": False, "trace_dir": str(trace)},
        }))
        active.append(trace)
        yield "http://localhost"
        active.pop()

    async def replay(case, requests, url, name, timeout, ttft_slo, itl_slo, warmup):
        calls.append((active[0], len(requests)))
        rows = []
        with (active[0] / "requests.jsonl").open("a") as stream:
            for item in requests:
                i = item["serial"]
                request_id = f"{len(calls)}-{i}"
                sent = i * 0.1 - item["arrival_offset_ns"] / 1e9
                rows.append({**item, **completion(sent, sent + 0.09), "arrival_offset_ns": item["arrival_offset_ns"],
                             "server_request_id": request_id, "finish_reason": "length", "status": 200,
                             "error": None, "timed_out": False, "sse_events": 1, "sse_gaps_ms": [],
                             "ttft_ms": sent * 1000 + 1, "slo_pass": sent * 1000 + 1 <= ttft_slo, "text": "ok"})
                stream.write(json.dumps({"request_id": request_id, "prompt_tokens": case.input_length,
                                         "output_tokens": 2, "finish_reason": "length", "itl_ms": [1]}) + "\n")
        return rows, len(requests) * 0.1, warmup

    monkeypatch.setitem(run.__globals__, "server", server)
    monkeypatch.setattr(production, "replay", replay)
    output = tmp_path / "capacity"
    args = parse_args(["--model", model, "--output", str(output), "--rates", "128", "20", "24",
                       "--requests", "32", "--rounds", "2", "--probe-requests", "14",
                       "--probes-once", "--concurrency", "2"])
    assert run(args) == 0
    assert len(launches) == 2 and not active
    assert [r for _, r in calls] == [32, 14, 14, 32]
    result = script["read"](output / "summary.json")
    primary, low, high = result["summary"]
    assert primary["mode"] == "saturation_target" and primary["requests"] == 64
    assert primary["output_tok_s"] == pytest.approx(20)
    assert primary["slo_pct"] < 100 and primary["steady_tok_s"] > 0
    assert primary["workload_sha256"] == script["read"](output / "client/aggregate.json")["workload_sha256"]
    assert [t["server_round"] for t in result["trials"]] == [1, 1, 1, 2]
    for probe in (low, high):
        assert probe["mode"] == "slo_probe" and probe["requests"] == 14
        assert probe["rounds"] == 1 and not probe["independent_primary"]
