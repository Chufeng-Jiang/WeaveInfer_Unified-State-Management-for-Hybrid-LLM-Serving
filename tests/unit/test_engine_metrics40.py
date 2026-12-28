"""Production diagnostics use request identity rather than arrival or finish order."""
import json

import pytest

from flexengine.research.analysis.production_engine import collect


def _save(root, name, records):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(map(json.dumps, records)), encoding="utf8")


def _req(key, hits=False, **fields):
    return {"request_id": key, "prefix_cache_hit": hits, "saved_prefill_tokens": int(hits) * 32,
            "preemptions": 0, "replayed_tokens": 0, "preemption_recovery_ms": [], **fields}


def _step(index, ids, count, **fields):
    return {"step": index, "request_ids": ids, "batch_size": len(ids), "gpu_ms": 10,
            "predicted_ms": 12, "predicted_p50_ms": 10,
            "cuda_graph_delta": {"replays": 1}, "kernel_launch_count": 75,
            "cuda_allocated_bytes": 80, "cuda_reserved_bytes": 95, "cuda_max_allocated_bytes": 100,
            "checkpoints": {"cold": {"offloads": count, "d2h_bytes": count * 32}}, **fields}


def _clients(root):
    _save(root, "client/r1/requests.jsonl", [{"server_request_id": "a"}, {"server_request_id": None}])
    _save(root, "client/r2/requests.jsonl", [{"server_request_id": "b"}])


def test_aggregate_filters_each_round_and_preserves_unknown_metrics(tmp_path):
    _clients(tmp_path)
    _save(tmp_path, "trace/run_metadata.json", [{"gpu_total_bytes": 100}])
    _save(tmp_path, "health.json", [{"checkpoints": {"cold": {"offloads": 30, "dtype": "int8"}}}])
    _save(tmp_path, "trace/requests.jsonl", [
        _req("warm", True, preemptions=1, preemption_recovery_ms=[10000]), _req("b"),
        _req("a", True, preemptions=2, preemption_recovery_ms=[14, 26], saved_prefill_tokens=64,
             effective_reused_tokens=32, replayed_tokens=4),
    ])
    _save(tmp_path, "trace/steps.jsonl", [
        _step(1, ["warm"], 15, predicted_ms=9999, cuda_allocated_bytes=100),
        _step(2, ["a"], 18, gpu_ms=20),
        _step(3, ["other-warmup"], 28, cuda_allocated_bytes=99),
        _step(4, ["b"], 30, cuda_allocated_bytes=70),
    ])
    result = collect(tmp_path)
    json.dumps(result, allow_nan=False)
    assert result["client_requests"] == 3 and result["matched_requests"] == 2
    assert result["state_cache_hit_rate"] == result["prefix_cache_hit_rate"] == 0.5
    assert result["effective_reused_tokens"] == 32 and result["saved_prefill_tokens"] == 64
    assert result["preemptions"] == result["preemption_recovery_n"] == 2
    assert result["preemption_recovery_mean_ms"] == result["preemption_recovery_p50_ms"] == 20
    assert result["preemption_recovery_p95_ms"] == pytest.approx(25.4)
    assert result["preemption_recovery_p99_ms"] == pytest.approx(25.88)
    assert result["replayed_tokens"] == 4 and result["gpu_memory_utilization"] == 0.8
    assert result["step_scope"] == "measured" and result["steps"] == 2
    assert result["graph_replays"] == 2 and result["kernel_launch_count"] == 150
    assert result["prediction_mae_ms"] == 5 and result["underestimate_pct"] == 50
    assert result["predicted_p50_mae_ms"] == 5
    assert result["cold"]["offloads"] == 30
    assert result["cold_measured"] == {"offloads": 5, "d2h_bytes": 160}


def test_legacy_steps_without_ids_do_not_leak_warmup(tmp_path):
    _clients(tmp_path)
    _save(tmp_path, "trace/requests.jsonl", [
        {"request_id": "a", "prefix_cache_hit": True, "saved_prefill_tokens": 32, "preemptions": 1},
    ])
    _save(tmp_path, "trace/steps.jsonl", [{"gpu_ms": 10, "predicted_ms": 11, "kernel_launch_count": 2}])
    out = collect(tmp_path)
    assert out["step_scope"] == "missing_request_ids"
    assert out["matched_requests"] == 1 and out["client_ids"] == 2
    assert out["saved_prefill_tokens"] == 32 and out["effective_reused_tokens"] is None
    assert out["preemptions"] == 1
    for field in ("steps", "preemption_recovery_mean_ms", "preemption_recovery_n",
                  "prediction_mae_ms", "kernel_launch_count", "gpu_memory_utilization", "graph_replays"):
        assert out[field] is None


def test_mixed_step_omitted_kernel_not_inferred_dense_kv_distinguished(tmp_path):
    _clients(tmp_path)
    _save(tmp_path, "health.json", [{"hybrid_state": None, "checkpoints": None}])
    _save(tmp_path, "trace/requests.jsonl", [_req("a", True), _req("b", True)])
    _save(tmp_path, "trace/steps.jsonl", [
        _step(1, ["a"], 2), _step(2, ["a", "warm"], 3, gpu_ms=100),
        _step(3, ["b"], 3, kernel_launch_count=None),
    ])
    out = collect(tmp_path)
    assert out["step_scope"] == "partial" and out["steps_mixed"] == 1
    assert out["graph_replays"] == 2 and out["kernel_launch_count"] is None
    assert out["preemption_recovery_n"] == 0 and out["preemption_recovery_mean_ms"] is None
    assert out["prefix_cache_hit_rate"] == 1 and out["state_cache_hit_rate"] is None
    assert out["prediction_mae_ms"] == 2


def test_external_engine_without_diagnostics_returns_nulls(tmp_path):
    _clients(tmp_path)
    result = collect(tmp_path)
    assert result["matched_requests"] == 0 and result["step_scope"] == "unavailable"
    for name in ("prefix_cache_hit_rate", "effective_reused_tokens", "preemptions", "cold",
                 "cold_measured", "gpu_memory_utilization", "kernel_launch_count", "graph_replays"):
        assert result[name] is None


def test_duplicate_ids_and_invalid_measurements_fail_closed(tmp_path):
    _clients(tmp_path)
    _save(tmp_path, "trace/requests.jsonl", [_req("a"), _req("a")])
    with pytest.raises(ValueError, match="duplicate measured server"):
        collect(tmp_path)
    _save(tmp_path, "trace/requests.jsonl", [_req("b", preemptions=1, preemption_recovery_ms=[float("nan")])])
    with pytest.raises(ValueError, match="duration"):
        collect(tmp_path)
    _save(tmp_path, "client/r3/requests.jsonl", [{"server_request_id": "b"}])
    with pytest.raises(ValueError, match="duplicate measured client"):
        collect(tmp_path)
