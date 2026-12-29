import pytest

from weaveinfer.research.benchmark.runner import (
    build_or_load_workload,
    load_workload_trace,
    save_workload_trace,
)


def test_saved_workload_trace_round_trips_and_rejects_wrong_identity(tmp_path):
    path = tmp_path / "trace.json"
    workload = [
        {"serial": 0, "prompt": "alpha", "max_output_tokens": 8},
        {"serial": 1, "prompt": "beta", "max_output_tokens": 4},
    ]
    save_workload_trace(path, "trace-a", workload)

    assert load_workload_trace(path, "trace-a") == workload
    with pytest.raises(ValueError, match="trace identity mismatch"):
        load_workload_trace(path, "trace-b")


def test_replay_consumes_saved_workload_without_regeneration(tmp_path):
    path = tmp_path / "trace.json"
    workload = [
        {"serial": 0, "prompt": "fixed alpha", "max_output_tokens": 8},
        {"serial": 1, "prompt": "fixed beta", "max_output_tokens": 4},
    ]
    save_workload_trace(path, "matched-trace", workload)

    loaded = build_or_load_workload(
        workload="w4",
        requests=2,
        max_output_tokens=128,
        seed=999,
        input_path=path,
        output_path=None,
        trace_identity="matched-trace",
    )

    assert loaded == workload
