"""End-to-end audit of paired suites using tiny, local traces."""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from runpy import run_path

import pytest

from weaveinfer.research.benchmark.production import canonical_json
from weaveinfer.research.benchmark.production_http import summarize
from weaveinfer.research.benchmark.production_workload import Case

script = run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "compare_serving41.py"))
compare = script["compare"]
RESOURCE_KEYS = script["RESOURCE_KEYS"]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".jsonl":
        path.write_text("".join(canonical_json(r) + "\n" for r in data))
    else:
        path.write_text(canonical_json(data))


def digest(data):
    return hashlib.sha256(canonical_json(data).encode()).hexdigest()


def suite(root, *, independent=False, prompt="abc", fail=False, wall=2, engine="weaveinfer"):
    case = Case("Qwen/Qwen3.5-9B", engine, 2, 3, 2, 0, "burst", "low")
    cfg = dict.fromkeys(RESOURCE_KEYS, 8)
    cfg.update(model=case.model, model_revision="rev", dtype="bfloat16", max_num_seqs=2)
    metadata = dict.fromkeys(("gpu", "torch", "cuda", "driver", "transformers"), "test")
    options = dict(asdict(case), id=case.id, revision="rev", served_model=case.model, seed=42, rate=2, warmup=1,
                   requested_per_round=2, smoke=True, independent_servers=independent, formal=False,
                   ttft_slo_ms=2000, itl_slo_ms=200, timeout=10)
    pooled, digests = [], []
    for n in (1, 2):
        r = root / "client" / f"r{n}"
        server = root / f"server-{n}" if independent else root
        if n == 1 or independent:
            steps, requests = [], []
            write(server / "server.json", {"engine": engine, "revision": "rev", "version": f"v{wall}"})
            write(server / "trace/run_metadata.json", dict(metadata, config=cfg))
        a, b, w = [f"{n}-{s}" for s in ("a", "b", "warm")]
        offered = [{"seed": n * 10 + i, "serial": i, "prompt": prompt, "arrival_offset_ns": 0} for i in range(2)]
        workload = {"warmup": [{"prompt": "abc"}], "requests": offered, "arrival_window_s": 1}
        write(r / "workload.json", workload)
        write(r / "warmup.jsonl", [{"server_request_id": w, "completed": True}])
        digests.append(digest(workload))
        rows = []
        for i, key in enumerate((a, b)):
            row = dict(offered[i], server_request_id=key, completed=True, status=200, ttft_ms=15,
                       client_queue_ms=5, latency_ms=20, timed_out=False, sse_events=2, sse_gaps_ms=[5],
                       finish_reason="length", input_tokens=3, output_tokens=2, visible_tokens=2,
                       token_itl_ms=[4], error=None, slo_pass=True)
            requests.append({"request_id": key, "output_tokens": 2, "prompt_tokens": 3, "finish_reason": "length",
                         "itl_ms": [4], "prefix_cache_hit": bool(i), "preemptions": 0, "effective_reused_tokens": i,
                         "replayed_tokens": 0, "saved_prefill_tokens": i, "error": None})
            if fail and n == 2 and i == 0:
                row.update(status=429, completed=False, slo_pass=False, error="rejected")
            rows.append(row)
        write(r / "requests.jsonl", rows)
        write(r / "summary.json", dict(options, repeat=n, workload_sha256=digests[-1], **summarize(rows, wall, 1)))
        pooled.extend(rows)
        for ids, p, d, ms in (([w], 3, 0, 1000), ([a], 3, 0, 1), ([a, b], 3, 1, 3), ([b], 0, 1, 2)):
            steps.append({"step": len(steps) + 1, "request_ids": ids, "batch_size": len(ids), "prefill_tokens": p,
                          "decode_tokens": d, "new_tokens": p + d, "gpu_ms": ms,
                          "cuda_graph_delta": {"replays": int(not p)}})
        write(server / "trace/requests.jsonl", requests)
        write(server / "trace/steps.jsonl", steps)
        write(server / "health.json", {"steps": len(steps)})
    write(root / "client/aggregate.json",
          dict(options, repeats=2, workload_sha256=digest(digests), **summarize(pooled, wall * 2, 2)))


@pytest.mark.parametrize("independent", [True, False])
def test_paired_costs_exclude_warmup_and_preserve_rounds(tmp_path, independent):
    a, b, out = (tmp_path / k for k in ("a", "b", "output"))
    suite(a, independent=independent)
    suite(b, independent=independent, wall=1)
    assert compare(a, b, out) == {"pairs": 1, "rounds": 2, "comparable": 1}
    with (out / "paired.csv").open() as f:
        row, = csv.DictReader(f)
    assert row["baseline_version"] == "v2" and row["candidate_version"] == "v1"
    assert float(row["output_tok_s_change_pct"]) == 100
    assert float(row["baseline_gpu_ms"]) == 12
    assert float(row["candidate_gpu_ms_per_1k_output"]) == 1500
    assert float(row["baseline_dispatch_ttft_p95_ms"]) == 10
    assert float(row["baseline_prefix_cache_hit_rate"]) == 0.5
    with (out / "rounds.csv").open() as f:
        trials = list(csv.DictReader(f))
    assert [r["repeat"] for r in trials] == ["1", "2"]
    assert [r["round_seed"] for r in trials] == ["10", "20"]
    assert all(r["candidate_graph_replays"] == r["baseline_mixed_steps"] == "1" for r in trials)
    assert all(float(r["baseline_mixed_tokens_per_step"]) == 4 for r in trials)


def test_failed_candidate_not_reported_as_speedup(tmp_path):
    a, b, out = (tmp_path / k for k in ("a", "b", "output"))
    suite(a)
    suite(b, wall=1, fail=True)
    assert compare(a, b, out)["comparable"] == 0
    with (out / "paired.csv").open() as f:
        row, = csv.DictReader(f)
    assert row["candidate_failures"] == "1" and row["output_tok_s_change_pct"] == ""
    with (out / "rounds.csv").open() as f:
        assert all(r["slo_change_pp"] == "" for r in csv.DictReader(f))


@pytest.mark.parametrize("issue", ["prompt", "missing_step", "profile", "controls", "round"])
def test_invalid_pairs_are_not_published(tmp_path, issue):
    a, b, out = (tmp_path / k for k in ("a", "b", "output"))
    suite(a)
    suite(b, prompt="xyz" if issue == "prompt" else "abc")
    if issue == "missing_step":
        path = b / "trace/steps.jsonl"
        path.write_text("\n".join(path.read_text().splitlines()[:-1]))
    elif issue == "profile":
        path = b / "server.json"
        write(path, dict(json.loads(path.read_text()), command=["--profile-kernels"]))
    elif issue == "controls":
        path = b / "trace/run_metadata.json"
        config = json.loads(path.read_text())
        config["config"]["dtype"] = "fp16"
        write(path, config)
    elif issue == "round":
        path = b / "client/r2/summary.json"
        write(path, dict(json.loads(path.read_text()), rate=4))
    with pytest.raises(ValueError):
        compare(a, b, out)
    assert not (out / "paired.csv").exists()


def test_isolated_mixed_probe_requires_complete_both_models(tmp_path):
    trials = []
    for model in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"):
        for p in (1, 2):
            trial = {"model": model, "decode": 16 - p, "prefill": p, "chunk": 64, "trials": 8, "warmup": 2,
                     "packed_steps": 10, "baseline_ms": 90, "packed_ms": 30}
            for name, n in (("mixed", 160), ("graph", 150), ("prefill", p * 10)):
                trial[name + "_rows"] = trial[name + "_top1"] = n
            trials.append("PACKED41 " + json.dumps(trial))
    path = tmp_path / "testing.log"
    path.write_text("\n".join(trials[:-1]))
    with pytest.raises(ValueError, match="both models"):
        script["export_mixed"](path, tmp_path)
    path.write_text("\n".join(trials))
    script["export_mixed"](path, tmp_path)
    with (tmp_path / "mixed.csv").open() as stream:
        stats = list(csv.DictReader(stream))
    assert len(stats) == 4 and all(float(r["speedup"]) == 3 for r in stats)
