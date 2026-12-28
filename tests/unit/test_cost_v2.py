"""Cost model v2 with synthetic timings and CUDA device properties. CPU only."""

import json
from types import SimpleNamespace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.scheduler.cost_model.model import ArchitectureCost


def make_cost(device="cpu"):
    config = SimpleNamespace(model_type="tiny", layer_types=["linear_attention", "full_attention"])
    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(nbytes=400_000_000)])
    return ArchitectureCost(SimpleNamespace(model=model, config=config, device=device), 8192, 32_000_000)


def test_first_execution_of_each_operation_is_isolated_from_predictions_and_errors():
    cost = make_cost()
    operations = [(32, 0, 0, 1), (0, 1, 32, 1), (32, 1, 33, 2)]
    for features in operations:
        cold = cost.estimate(*features)
        assert cold.confidence == 0
        cost.observe(*features, 1200.0)
        assert cost.stats()["last_warmup"] and cost.estimate(*features) == cold
    assert cost.stats()["warmup_observations"] == 3
    assert cost.stats()["bins"] == len(cost.errors) == 0
    assert cost.stats()["p95_miss_rate"] is cost.stats()["p50_mae_ms"] is None
    features = operations[0]
    initial = cost.predict(*features)
    cost.observe(*features, initial + 3)
    cost.observe(*features, initial + 2)
    stats = cost.stats()
    assert stats["steady_observations"] == 2 and not stats["last_warmup"]
    assert stats["p95_miss_rate"] == 0.5 and stats["p50_mae_ms"] == pytest.approx(2)
    assert stats["observations"] == 5


def test_context_and_mixed_batch_composition_do_not_share_exact_samples():
    cost = make_cost()
    cases = {
        (64, 1, 128, 4): 10.0,
        (64, 1, 8192, 4): 25.0,
        (64, 2, 8192, 4): 13.0,
        (64, 2, 8192, 5): 18.0,
    }
    for features, ms in cases.items():
        for _ in range(10):
            cost.observe(*features, ms)
    assert cost.stats()["bins"] == len(cases)
    for features, ms in cases.items():
        estimate = cost.estimate(*features)
        assert estimate.p50_ms == estimate.p95_ms == cost.predict(*features) == pytest.approx(ms)
        assert 0 < estimate.confidence <= 1
    neighbor = cost.estimate(64, 1, 16384, 4)
    assert 0 < neighbor.confidence < cost.estimate(64, 1, 8192, 4).confidence
    assert cost.estimate(0, 1, 8192, 1).confidence == 0


def test_sparse_bin_resists_isolated_stall_but_adapts_to_sustained_change():
    cost = make_cost()
    features = (0, 4, 256, 4)
    for ms in (500, 4, 4, 4, 5, 1000):
        cost.observe(*features, ms)
    sparse = cost.estimate(*features)
    assert sparse.p50_ms == pytest.approx(4)
    assert 5 <= sparse.p95_ms <= 6.01
    for _ in range(64):
        cost.observe(*features, 20)
    stable = cost.estimate(*features)
    assert stable.p50_ms == stable.p95_ms == pytest.approx(20)
    assert sparse.confidence < stable.confidence <= 1
    before = cost.stats()
    for bad in (0, -1, float("nan"), float("inf")):
        cost.observe(*features, bad)
    assert cost.stats() == before and cost.estimate(*features) == stable


@pytest.fixture
def gpu(monkeypatch):
    props = SimpleNamespace(
        name="Synthetic GPU",
        total_memory=32 << 30,
        major=12,
        minor=0,
        multi_processor_count=128,
        memory_clock_rate=10_000_000,
        memory_bus_width=512,
        clock_rate=2_000_000,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    return make_cost("cuda:1")


def test_gpu_properties_inform_priors(gpu):
    generic = make_cost()
    assert gpu.predict(0, 1, 512) < generic.predict(0, 1, 512)
    assert gpu.predict(4096) < generic.predict(4096)
    assert gpu.save_ms < generic.save_ms
    assert gpu.stats()["gpu_sm_count"] == 128
    assert gpu.stats()["gpu_capability"] == [12, 0]


def write_legacy_trace(directory, cost, **identity):
    config = EngineConfig(device="cuda:0")
    meta = {"config": vars(config), "gpu": "Synthetic GPU", "gpu_total_bytes": 32 << 30, **identity}
    (directory / "run_metadata.json").write_text(json.dumps(meta), encoding="utf8")
    layout = {k: cost.stats()[k] for k in ("family", "kv_bytes_per_token", "state_bytes_per_request")}
    step = {"batch_size": 1, "context_tokens": 128, "prefill_tokens": 0, "decode_tokens": 1, "cost_model": layout}
    rows = [dict(step, gpu_ms=ms) for ms in (999.0, 4.0, 4.0, 4.0)]
    (directory / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return config


def test_v1_trace_with_matching_hardware_excludes_first_step(tmp_path, gpu):
    config = write_legacy_trace(tmp_path, gpu)
    assert gpu.calibrate(tmp_path, config) == 3
    assert gpu.stats()["offline_warmup"] == 1
    assert gpu.stats()["observations"] == 0
    assert gpu.predict(0, 1, 128, 1) == pytest.approx(4.0)


@pytest.mark.parametrize(
    ("key", "other"),
    [
        ("gpu", None),
        ("gpu", "Other GPU"),
        ("gpu_total_bytes", 16 << 30),
        ("gpu_capability", [9, 0]),
        ("gpu_sm_count", 64),
    ],
)
def test_offline_gpu_identity_checked_before_loading(tmp_path, gpu, key, other):
    config = write_legacy_trace(tmp_path, gpu, **{key: other})
    with pytest.raises(ValueError, match=key):
        gpu.calibrate(tmp_path, config)
    assert gpu.stats()["bins"] == gpu.stats()["offline_samples"] == 0


def test_same_trace_replay_predicts_before_observing_and_keeps_warmup_history():
    from weaveinfer.research.analysis.replay_cost import replay

    rows = [
        {"prefill_tokens": 0, "decode_tokens": 1, "context_tokens": 16,
         "batch_size": 1, "predicted_ms": 27, "gpu_ms": value}
        for value in (777, 4, 20, 3)
    ]
    pairs = replay(rows, 2, make_cost())
    assert len(pairs) == 2
    assert pairs[0] == pytest.approx((20, 27, 4, 4))
    assert pairs[1] == pytest.approx((3, 27, 12, 20))
    with pytest.raises(ValueError, match="invalid warmup"):
        replay(rows, len(rows), make_cost())


def test_sparse_margin_is_causal_bounded_and_operation_specific():
    cost = make_cost()
    f = (0, 1, 256, 1)
    cost.observe(*f, 999)  # excluded warmup
    error = 0.0
    for i in range(8):
        before = cost.estimate(*f)
        assert cost.stats()["p95_sparse_margin"]["decode"] == 0
        assert cost.estimate(*f) == before
        actual = 20 if i % 2 else 1
        error += abs(before.p95_ms - actual)
        cost.observe(*f, actual)
    assert cost.stats()["p95_mae_ms"] == pytest.approx(error / 8)
    margins = cost.stats()["p95_sparse_margin"]
    assert margins["prefill"] == margins["mixed"] == 0
    assert 0 < margins["decode"] <= 0.10
    # Only the new bucket borrows the extra margin.
    cost.observe(0, 2, 256, 2, 5.0)
    sparse = cost.estimate(0, 2, 256, 2)
    assert sparse.p95_ms == pytest.approx(sparse.p50_ms * (1 + margins["decode"]))
    assert cost.predict(*f) == pytest.approx(20)


def test_p95_tracks_a_sustained_drop_without_reacting_to_one_fast_step():
    cost = make_cost()
    f = (0, 4, 768, 4)
    for _ in range(12):
        cost.observe(*f, 12.0)
    cost.observe(*f, 8.0)
    assert cost.predict(*f) == pytest.approx(12)
    for _ in range(16):
        cost.observe(*f, 8.0)
    estimate = cost.estimate(*f)
    assert estimate.p50_ms == pytest.approx(8)
    assert estimate.p50_ms <= estimate.p95_ms < 9


def test_hybrid_neighbor_scaling_and_mixed_cold_start_use_previous_batches_only():
    cost = make_cost()
    for _ in range(3):
        cost.observe(32, 0, 0, 1, 70)
        cost.observe(0, 1, 128, 1, 40)
    small = cost.estimate(0, 1, 128, 1)
    larger = cost.estimate(0, 3, 384, 3)
    assert small.p95_ms < larger.p95_ms
    assert larger.confidence < small.confidence
    cold = cost.estimate(32, 1, 128, 2)
    assert cold.confidence == 0 and cold.p95_ms == pytest.approx(110)
    cost.observe(32, 1, 128, 2, 999)
    assert cost.estimate(32, 1, 128, 2) == cold
    cost.observe(32, 1, 128, 2, 85)
    assert cost.predict(32, 1, 128, 2) == pytest.approx(85)
