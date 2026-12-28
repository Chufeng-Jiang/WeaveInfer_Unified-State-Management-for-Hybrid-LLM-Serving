"""Deterministic checks for operator priors, effective GPU rates and trace identity."""

import json
from types import SimpleNamespace

import pytest
import torch

from flexengine.core.config import EngineConfig
from flexengine.scheduler.cost_model import operators as cost_operators
from flexengine.scheduler.cost_model.model import ArchitectureCost


def make_cost(device="cpu", family="qwen3_5_text"):
    cfg = SimpleNamespace(
        layer_types=["linear_attention", "full_attention", "mlp"],
        num_attention_heads=8,
        head_dim=32,
        model_type=family,
    )
    names = (
        ["model.layers.0.linear_attn.proj", "model.layers.1.self_attn.proj", "model.layers.0.mlp.proj"]
        if family != "nemotron_h"
        else [f"model.layers.{i}.mixer.proj" for i in range(3)]
    )
    model = SimpleNamespace(
        named_parameters=lambda: [
            (name, torch.empty(n, device="meta", dtype=torch.bfloat16))
            for name, n in zip([*names, "lm_head.weight"], (40_000, 50_000, 80_000, 10_000), strict=True)
        ]
    )
    return ArchitectureCost(SimpleNamespace(config=cfg, model=model, device=device), 4096, 48 * 2**20)


def path_config(**kwargs):
    opts = vars(EngineConfig(device="cpu")).copy()
    opts.update(hybrid_kernels=False, selective_lm_head=False)
    opts.update(kwargs)
    return SimpleNamespace(**opts)


@pytest.mark.parametrize("family", ["qwen3_5_text", "olmo_hybrid", "nemotron_h"])
def test_decomposition_and_whole_mixed_step_calibration(family):
    cost = make_cost(family=family)
    assert cost.stats()["operator_bytes"] == {
        "linear": 80_000,
        "attention": 100_000,
        "mlp": 160_000,
        "overhead": 20_000,
    }
    assert cost.weights == 360_000
    f = (128, 2, 512, 3)
    terms = cost.components(*f)
    assert all(t > 0 for t in terms)
    assert sum(terms) == cost.predict(*f)
    assert cost.components(128, 2, 2048, 3).attention > terms.attention
    assert cost.components(1024, 2, 512, 3).mlp > terms.mlp
    cost.observe(*f, 1200)
    assert cost.stats()["last_step"]["observed_factor"] is None
    cost.observe(*f, 0.8 * sum(terms))
    step = cost.stats()["last_step"]
    assert step["operation"] == "mixed"
    assert step["prior_terms_ms"] == terms._asdict()
    assert step["p50_factor"] == pytest.approx(1)
    assert step["observed_factor"] == pytest.approx(0.8)
    cost.observe(*f, 0.9 * sum(terms))
    assert cost.stats()["last_step"]["p50_factor"] == pytest.approx(0.8)
    assert cost.estimate(*f).p50_ms == pytest.approx(0.85 * sum(terms))
    assert not cost.estimate(0, 2, 512, 2).confidence
    json.dumps(cost.stats(), allow_nan=False)


def test_gpu_calibration_is_opt_in_and_must_precede_training(monkeypatch):
    props = SimpleNamespace(name="gpu", major=12, minor=0, multi_processor_count=96, total_memory=32 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    calls = []

    def mock_rates(device, dtype):
        calls.append((device, dtype))
        return {"bytes_per_ms": 900e6, "flops_per_ms": 125e9}

    monkeypatch.setattr(cost_operators, "measure_cuda", mock_rates)
    baseline, measured = make_cost("cuda:1"), make_cost("cuda:1")
    base = path_config(device="cuda:1", attention_backend="triton")
    baseline.configure(base)
    assert not calls and baseline.stats()["microbench"] is None
    params = path_config(device="cuda:1", attention_backend="triton", hybrid_kernels=True, cost_microbench=True)
    measured.configure(params)
    measured.configure(params)
    assert calls == [("cuda:1", "bfloat16")]
    assert measured.compute == 125e9 and measured.bandwidth == 900e6
    assert measured.save_ms < baseline.save_ms
    # Two reads and two writes of the gathered copies are avoided in the direct slot path.
    assert baseline.components(0, 4, 256, 4).state == pytest.approx(6 * 4 * baseline.state_bytes / 300e6)
    assert measured.components(0, 4, 256, 4).state == pytest.approx(2 * 4 * measured.state_bytes / 900e6)
    measured.observe(0, 4, 256, 4, 70)
    with pytest.raises(RuntimeError, match="active"):
        measured.configure(params)


def test_cpu_explicit_microbench_fails_before_loading_samples():
    cost = make_cost()
    with pytest.raises(ValueError, match="CUDA"):
        cost.configure(path_config(cost_microbench=True))
    assert cost.stats()["microbench"] is None
    assert cost.stats()["execution_path"] is None


def write_trace(tmp_path, cfg, stats):
    (tmp_path / "run_metadata.json").write_text(json.dumps({"config": vars(cfg)}))
    row = {"batch_size": 1, "prefill_tokens": 0, "decode_tokens": 1, "context_tokens": 16, "model_ms": 15}
    (tmp_path / "steps.jsonl").write_text("".join(json.dumps(dict(row, cost_model=s)) + "\n" for s in stats))


@pytest.mark.parametrize("field", ["batched_decode", "selective_lm_head", "cuda_graph", "hybrid_kernels", "packed_prefill"])
def test_reject_different_execution_path_before_seeding(tmp_path, field):
    original, cost = make_cost(), make_cost()
    old = path_config()
    original.configure(old)
    write_trace(tmp_path, old, [original.stats()])
    changed = path_config(**{field: not getattr(old, field)})
    cost.configure(changed)
    with pytest.raises(ValueError, match=field):
        cost.calibrate(tmp_path, changed)
    assert not cost.samples


def test_legacy_paths_and_late_mixed_profiles(tmp_path):
    cost = make_cost()
    cfg = path_config()
    cost.configure(cfg)
    legacy = vars(cfg).copy()
    for field in ("hybrid_kernels", "selective_lm_head"):
        del legacy[field]
    stats = cost.stats()
    current = dict(stats)
    del current["execution_path"]
    write_trace(tmp_path, SimpleNamespace(**legacy), [current])
    assert cost.calibrate(tmp_path, cfg) == 1
    wrong = dict(stats, execution_path={**stats["execution_path"], "hybrid_kernels": True})
    write_trace(tmp_path, cfg, [stats, wrong])
    with pytest.raises(ValueError, match="steps.jsonl:2"):
        cost.calibrate(tmp_path, cfg)
    assert cost.offline_samples == 1


@pytest.mark.parametrize("family", ["olmo_hybrid", "nemotron_h"])
def test_direct_slot_priors_only_when_kernel_active(monkeypatch, family):
    props = SimpleNamespace(name="gpu", major=12, minor=0, multi_processor_count=96, total_memory=32 << 30)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    values = {}
    for enabled in (False, True):
        cost = make_cost("cuda:0", family=family)
        cost.configure(path_config(device="cuda:0", attention_backend="triton", hybrid_kernels=enabled))
        values[enabled] = cost.components(0, 4, 128, 4)
    # Both paths touch the pool directly, but the fast path shares mixer dispatch.
    assert values[True].linear < values[False].linear
    assert values[True].state == values[False].state
