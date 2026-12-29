"""End-to-end paired report checks with deterministic requests and decode samples."""
import csv
import json
from dataclasses import asdict

import pytest

from weaveinfer.benchmarks import benchmark_capacity as capacity
from weaveinfer.benchmarks import benchmark_decode as decode
from weaveinfer.benchmarks.compare_capacity import compare
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.benchmark.production_http import summarize
from weaveinfer.research.benchmark.production_workload import Case

MODEL = "Qwen/Qwen3.5-4B"
ENV = {"model": MODEL, "revision": MODEL_REVISIONS[MODEL], "gpu": "test", "torch": "torch", "cuda": "cuda"}
CASE = Case(MODEL, "weaveinfer", 2, 128, 32, 50, "burst", "low")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf8")


def csv_rows(root, name):
    with (root / f"{name}.csv").open() as fp:
        return list(csv.DictReader(fp))


def http(root, version, duration, fail=False):
    server = root / "server-1"
    client = root / "client/r1"
    config = {"model": MODEL, "model_revision": ENV["revision"], "dtype": "bfloat16", "profile_kernels": False,
                  "packed_prefill": True, "max_num_seqs": 2, "max_num_batched_tokens": 512}
    if version == "4.2.0":
        config["packed_numerics"] = "auto"
    env = dict(ENV, driver="driver", transformers="transformers", config=config)
    write(server / "server.json", {"version": version, "revision": ENV["revision"]})
    write(server / "trace/run_metadata.json", env)
    items = [{"serial": i, "seed": i, "arrival_offset_ns": 0, "prompt": f"test {i}"} for i in range(8)]
    workload = {"requests": items, "warmup": [], "arrival_window_s": 0.5}
    rows, trace = [], []
    for i, item in enumerate(items):
        ok = not (fail and i == 4)
        rows.append(dict(item, server_request_id=str(i), status=200 if ok else 429,
                         error=None if ok else "overload", completed=ok, timed_out=False,
                         finish_reason="length" if ok else None, slo_pass=ok, sse_events=2, sse_gaps_ms=[1.0],
                         token_source="engine", input_tokens=128, output_tokens=2 if ok else None,
                         visible_tokens=2, token_itl_ms=[1.0], ttft_ms=i * 60.0 + 5,
                         client_queue_ms=i * 60.0, latency_ms=1000 * duration * (i + 1) / 8))
        trace.append({"request_id": str(i), "prompt_tokens": 128, "output_tokens": 2, "itl_ms": [1.0],
                          "finish_reason": "length", "error": None})
    write(client / "workload.json", workload)
    for path, items in ((client / "requests.jsonl", rows), (server / "trace/requests.jsonl", trace)):
        path.write_text("".join(json.dumps(row) + "\n" for row in items))
    stats = dict(asdict(CASE), revision=ENV["revision"], seed=42, rate=128.0, warmup=0, id=CASE.id,
                 ttft_slo_ms=2000, itl_slo_ms=200, requested_per_round=len(rows), timeout=600, served_model=MODEL,
                 workload_sha256=capacity.digest(workload), formal=False, smoke=True, independent_servers=True,
                 **summarize(rows, duration, 0.5))
    write(client / "summary.json", stats)
    window = capacity.completion_window(rows, duration, 2)
    trial = dict(stats, mode="saturation_target", server_round=1, primary=True, completion_window=window,
                 steady_tok_s=window["tok_s"] if window else None)
    report = dict(env, version=version, case=CASE.id, rates=[128.0], seed=42, warmup=0, ttft_slo_ms=2000,
                  itl_slo_ms=200, trials=[trial], summary=[capacity.summarize_rate([trial], rows, 128, 128)])
    write(root / "summary.json", report)
    return report


def decode_json(path, version, duration, last_id=2):
    samples = [{f"{k}_ms": duration for k in decode.TIMERS}] * 2
    top = [[0, 1], [2, last_id]]
    stats = decode.summarize(2, samples)
    trial = dict(stats, bucket=2, samples=samples, round=1, input_sha256=decode.digest([[1], [2]]),
                 top1=top, top1_sha256=decode.digest(top))
    summary = dict(stats, bucket=2, input_sha256=decode.digest([trial["input_sha256"]]),
                   top1_sha256=decode.digest([trial["top1_sha256"]]))
    data = dict(ENV, version=version, dtype="bfloat16", rows=[2], seed=42, prefix=128,
                warmup=1, steps=2, rounds=1, summary=[summary], trials=[trial])
    write(path, data)
    return data


@pytest.fixture
def runs(tmp_path):
    a, b, out = (tmp_path / name for name in ("a", "b", "out"))
    http(a, "4.1.0", 1.25)
    http(b, "4.2.0", 1.0)
    return a, b, out


def test_report_preserves_wall_window_slo_and_decode_counts(runs):
    a, b, out = runs
    decode_json(a / "decode.json", "4.1.0", 2.0)
    decode_json(b / "decode.json", "4.2.0", 1.5)
    stats = compare(a, b, out, a / "decode.json", b / "decode.json")
    assert stats == {"paired": 1, "rounds": 1, "decode": 1, "decode_rounds": 1}
    for name in ("paired", "rounds"):
        row, = csv_rows(out, name)
        assert row["comparable"] == row["audited"] == "True"
        assert float(row["output_tok_s_change_pct"]) == 25
        assert float(row["candidate_steady_tok_s"]) > 0
        assert float(row["candidate_slo_pct"]) == 100
    for name in ("decode", "decode_rounds"):
        row, = csv_rows(out, name)
        assert row["positions"] == row["top1_equal"] == "4"
        assert float(row["graph_mean_ms_change_pct"]) == -25
        assert float(row["wall_tok_s_change_pct"]) == pytest.approx(100 / 3)
    with pytest.raises(FileExistsError):
        compare(*runs)


def test_retain_failed_or_disagreeing_runs_without_speedups(runs):
    a, b, out = runs
    http(b, "4.2.0", 1.0, fail=True)
    decode_json(a / "decode.json", "4.1.0", 2.0)
    decode_json(b / "decode.json", "4.2.0", 1.0, last_id=3)
    compare(a, b, out, a / "decode.json", b / "decode.json")
    paired, = csv_rows(out, "paired")
    assert paired["candidate_failures"] == "1"
    assert paired["comparable"] == "False" and not paired["output_tok_s_change_pct"]
    row, = csv_rows(out, "decode")
    assert row["top1_equal"] == "3" and not row["graph_mean_ms_change_pct"]
    assert row["candidate_graph_mean_ms"] == "1.0"


@pytest.mark.parametrize("file", ["workload", "version", "config", "top1", "timing", "seed"])
def test_refuse_unmatched_or_tampered_inputs(runs, file):
    a, b, out = runs
    decode_json(a / "decode.json", "4.1.0", 2.0)
    d = decode_json(b / "decode.json", "4.2.0", 1.5)
    if file == "workload":
        path = b / "client/r1/workload.json"
        w = capacity.read(path)
        w["requests"][0]["prompt"] = "different"
        write(path, w)
    elif file == "version":
        write(b / "server-1/server.json", {"version": "4.1.0", "revision": ENV["revision"]})
    elif file == "config":
        for path in (b / "summary.json", b / "server-1/trace/run_metadata.json"):
            meta = capacity.read(path)
            meta["config"]["max_num_batched_tokens"] = 256
            write(path, meta)
    elif file == "seed":
        d["seed"] += 1
    elif file == "top1":
        d["trials"][0]["top1"][1][0] += 1
    else:
        d["trials"][0]["samples"][0]["wall_ms"] += 1
    write(b / "decode.json", d)
    with pytest.raises(ValueError):
        compare(a, b, out, a / "decode.json", b / "decode.json")
    assert not out.exists()


def test_summary_only_reports_are_identified_and_still_check_workloads(runs):
    a, b, out = runs
    for root in (a, b):
        write(root / "summary/summary.json", capacity.read(root / "summary.json"))
    compare(a / "summary", b / "summary", out)
    row, = csv_rows(out, "paired")
    assert row["audited"] == "False"
    assert not (out / "decode.csv").exists()
    data = capacity.read(b / "summary/summary.json")
    data["trials"][0]["workload_sha256"] = "a" * 64
    data["summary"][0]["workload_sha256"] = capacity.digest(["a" * 64])
    write(b / "summary/summary.json", data)
    with pytest.raises(ValueError, match="workload_sha256"):
        compare(a / "summary", b / "summary", out / "invalid")

def test_compare_versions_from_inputs(tmp_path):
    a, b, out = (tmp_path / k for k in ("a", "b", "out"))
    http(a, "5.0.0", 1.25)
    http(b, "5.1.0", 1.0)
    with pytest.raises(ValueError, match="version"):
        compare(a, b, out, candidate_version="5.0.0")
    compare(a, b, out, baseline_version="5.0.0")
    row, = csv_rows(out, "paired")
    assert (row["baseline_version"], row["candidate_version"]) == ("5.0.0", "5.1.0")
