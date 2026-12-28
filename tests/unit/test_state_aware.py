"""Deterministic CPU tests for the cost model and deadline-based planner."""

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from flexengine.core.config import EngineConfig
from flexengine.core.request import Request
from flexengine.execution.capabilities import ExecutionCapabilities
from flexengine.memory.allocator import CacheLayout, PagedKVCache
from flexengine.scheduler import policies, state_aware
from flexengine.scheduler.cost_model.model import ArchitectureCost
from flexengine.scheduler.state_aware import StateAwareScheduler


def profile(device="cpu"):
    # Synthetic weight sizes exercise both cold-start bounds without loading a model.
    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(nbytes=n) for n in (100_000_000, 200_000_000)])
    config = SimpleNamespace(model_type="test", layer_types=["linear_attention", "full_attention", "mamba"])
    return ArchitectureCost(
        SimpleNamespace(model=model, config=config, device=device), kv_per_token=3000, state_bytes=30_000_000
    )


def test_memory_compute_and_replay_costs():
    cost = profile()
    assert cost.predict(0, 1, 1000, 2) == pytest.approx(0.05 + 1 + 0.01 + 0.4 + 0.1)
    assert cost.predict(1000) == pytest.approx(0.05 + 6 + 0.05)
    assert cost.save_ms == cost.restore_ms == pytest.approx(0.11)
    assert cost.replay_ms(0, 128) == 0
    assert cost.replay_ms(265, 128) == pytest.approx(2 * cost.predict(128) + cost.predict(9))


def test_calibration_uses_p95_and_keeps_models_and_operations_separate():
    cost = profile()
    cold = profile()
    cost.observe(128, 0, 0, 1, 1000.0)  # First prefill is warmup.
    for scale in range(1, 21):
        cost.observe(128, 0, 0, 1, cold.predict(128) * scale)
    assert cost.predict(128) == pytest.approx(cold.predict(128) * 19)
    # A neighboring prefill bin inherits calibration. Decode and mixed batches do not.
    assert cost.predict(64) > cold.predict(64)
    assert cost.predict(0, 2) == cold.predict(0, 2)
    assert cost.predict(64, 2) == cold.predict(64, 2)
    assert cold.stats()["observations"] == 0
    assert cost.stats()["bins"] == 1
    for _ in range(64):
        cost.observe(128, 0, 0, 1, cold.predict(128))
    assert cost.predict(128) == pytest.approx(cold.predict(128))


def trace_step(cost):
    return {
        "cost_model": cost.stats(),
        "batch_size": 2,
        "context_tokens": 1024,
        "prefill_tokens": 32,
        "decode_tokens": 1,
        "gpu_ms": 3.5,
        "executor_wall_ms": 6.25,
    }


def write_trace(path, config, steps, **hardware):
    metadata = {"model": config.model, "model_revision": config.model_revision, "config": vars(config), **hardware}
    (path / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf8")
    (path / "steps.jsonl").write_text("".join(json.dumps(step) + "\n" for step in steps), encoding="utf8")


@pytest.mark.parametrize(("device", "expected"), [("cuda:1", 3.5), ("cpu", 6.25)])
def test_trace_calibration_seeds_bins_without_online_observations(tmp_path, monkeypatch, device, expected):
    props = SimpleNamespace(name="Fake", total_memory=1024, major=12, minor=0, multi_processor_count=64)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    cost = profile(device)
    config = EngineConfig(device=device, model_revision="abc")
    steps = [trace_step(cost) for _ in range(205)]
    del steps[0]["context_tokens"]  # A legacy row must not be treated as zero context.
    if device == "cpu":
        for step in steps:
            step["gpu_ms"] = None
    steps[1]["cost_model"]["last_warmup"] = True
    write_trace(tmp_path, config, steps, **cost.hardware)
    current = replace(
        config, device="cuda:0" if device.startswith("cuda") else "cpu", scheduler_policy="state_aware"
    )
    assert cost.calibrate(tmp_path, current) == 203
    assert cost.predict(32, 1, 1024, 2) == pytest.approx(expected)
    assert cost.stats()["offline_samples"] == 203
    assert cost.stats()["observations"] == cost.bad_windows == 0
    assert not cost.errors and not cost.fallback
    assert cost.stats()["offline_warmup"] == 1
    cost.observe(32, 1, 1024, 2, 1000.0)
    assert cost.predict(32, 1, 1024, 2) == pytest.approx(expected)
    assert not cost.errors
    cost.observe(32, 1, 1024, 2, expected + 5)
    assert cost.stats()["observations"] == 2
    assert cost.stats()["steady_observations"] == len(cost.errors) == 1
    assert cost.stats()["offline_samples"] == 203


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "another-model"),
        ("model_revision", "different"),
        ("dtype", "float16"),
        ("attention_backend", "triton"),
        ("rmsnorm_backend", "triton"),
        ("hybrid_state_backend", "reference"),
        ("device", "cpu"),
        ("cuda_graph", True),
        ("kv_block_size", 32),
    ],
)
def test_trace_calibration_rejects_incompatible_engine(tmp_path, field, value):
    cost = profile()
    config = EngineConfig(model_revision="abc")
    write_trace(tmp_path, config, [trace_step(cost)])
    with pytest.raises(ValueError, match=field):
        cost.calibrate(tmp_path, replace(config, **{field: value}))
    assert cost.stats()["offline_samples"] == cost.stats()["bins"] == 0


@pytest.mark.parametrize("field", ["family", "kv_bytes_per_token", "state_bytes_per_request"])
def test_late_layout_mismatch_leaves_profile_unchanged(tmp_path, field):
    cost = profile()
    cost.observe(32, 1, 1024, 2, 1000.0)
    cost.observe(32, 1, 1024, 2, 1.5)
    before = cost.stats()
    first, second = trace_step(cost), trace_step(cost)
    second["cost_model"][field] = "incompatible"
    config = EngineConfig(device="cpu")
    write_trace(tmp_path, config, [first, second])
    with pytest.raises(ValueError, match="layout"):
        cost.calibrate(tmp_path, config)
    assert cost.stats() == before
    assert cost.predict(32, 1, 1024, 2) == pytest.approx(1.5)


@pytest.mark.parametrize(
    "invalid", [{"executor_wall_ms": float("nan")}, {"context_tokens": -1}, {"batch_size": 0}]
)
def test_invalid_and_legacy_steps_cannot_seed_predictions(tmp_path, invalid):
    cost = profile()
    config = EngineConfig(device="cpu")
    step = trace_step(cost)
    write_trace(tmp_path, config, [step, {**step, **invalid}])
    with pytest.raises(ValueError, match="steps.jsonl:2"):
        cost.calibrate(tmp_path, config)
    del step["context_tokens"]
    write_trace(tmp_path, config, [step])
    with pytest.raises(ValueError, match="context_tokens"):
        cost.calibrate(tmp_path, config)
    assert cost.stats()["offline_samples"] == cost.stats()["bins"] == 0


def test_fallback_needs_two_consecutive_windows_above_fifteen_percent():
    cost = profile()

    cost.observe(32, 0, 0, 1, 1000.0)

    def window(misses):
        for i in range(100):
            actual = cost.predict(32) * (1.1 if i < misses else 0.9)
            cost.observe(32, 0, 0, 1, actual)
        return cost.stats()["fallback"]

    assert not window(16)
    assert not window(15)
    assert not window(16)
    assert window(16)
    assert not window(0)
    assert cost.stats()["steady_observations"] == 500


NOW = 100.0


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.setattr(state_aware, "monotonic", lambda: NOW)
    monkeypatch.setattr(policies, "monotonic", lambda: NOW)
    config = EngineConfig(max_num_batched_tokens=128, prefill_chunk_size=128, ttft_slo_ms=500, itl_slo_ms=100)
    cache = PagedKVCache(CacheLayout(1, 16, 16, 1, 2))
    # One millisecond per token makes the ITL cutoffs explicit.
    cost = SimpleNamespace(
        fallback=False,
        restore_ms=2.0,
        replay_ms=lambda tokens, chunk: float(tokens),
        predict=lambda prefill, decode, context, sequences: float(prefill + decode),
    )
    return StateAwareScheduler(config, cost, cache, checkpoints=None, capabilities=ExecutionCapabilities())


def request(name, length, *, age_ms=0, since_token_ms=None):
    req = Request(name, list(range(length)), max_tokens=32, arrived=NOW - age_ms / 1000)
    if since_token_ms is not None:
        req.generated_ids = [42]
        req.cached_tokens = length
        req.last_token_at = NOW - since_token_ms / 1000
    return req


def test_admission_accounts_for_checkpoint_cost_priority_and_overdue_head(scheduler):
    head, peer = request("head", 32), request("peer", 80)
    waiting = [head, peer]
    assert scheduler.waiting_candidate(waiting) is head
    scheduler.checkpoints = SimpleNamespace(match=lambda prompt: 64 if len(prompt) == 80 else 0)
    assert scheduler.waiting_candidate(waiting) is peer
    scheduler.cost.restore_ms = 40
    assert scheduler.waiting_candidate(waiting) is head
    peer.priority = 4
    assert scheduler.waiting_candidate(waiting) is peer
    head.arrived = NOW - 0.6
    assert scheduler.waiting_candidate(waiting) is head


@pytest.mark.parametrize(("elapsed", "chunk_size"), [(30, 64), (60, 32), (90, 0)])
def test_earliest_decode_deadline_controls_mixed_chunk_size(scheduler, elapsed, chunk_size):
    urgent = request("urgent", 5, age_ms=2000, since_token_ms=elapsed)
    later = request("later", 6, age_ms=3000, since_token_ms=10)
    fill = request("fill", 128, age_ms=100)
    assert scheduler.slack(urgent, NOW) == pytest.approx(100 - elapsed)
    assert scheduler.slack(fill, NOW) == pytest.approx(400)
    plan = scheduler.plan([later, fill, urgent])
    assert [(c.request_id, c.start, c.input_ids) for c in plan[:2]] == [
        ("urgent", 5, [42]),
        ("later", 6, [42]),
    ]
    assert [c.input_ids for c in plan[2:]] == ([list(range(chunk_size))] if chunk_size else [])
    assert scheduler.last_prediction_ms == 2 + chunk_size


def test_full_decode_batch_makes_progress_for_oldest_prefill(scheduler):
    scheduler.token_budget = 1
    oldest = request("old", 80, age_ms=100)
    batch = [request("new", 4), request("decode", 10, since_token_ms=5), oldest]
    for _ in range(7):
        assert scheduler.plan(batch)[0].request_id == "decode"
    assert scheduler.plan(batch) == [policies.Chunk("old", [0], 0)]
    oldest.arrived = NOW - 1
    assert scheduler.plan(batch) == [policies.Chunk("old", [0], 0)]


def test_partial_page_and_free_page_limit_growth_without_evicting_a_peer(scheduler):
    cache = scheduler.cache
    cache.reserve("peer", 14 * 16)
    cache.reserve("fill", 13)
    fill = request("fill", 128)
    fill.cached_tokens = 13
    assert scheduler.plan([fill]) == [policies.Chunk("fill", list(range(13, 32)), 13)]
    assert cache.free_blocks == 1  # Planning has no allocation side effects.


@pytest.mark.parametrize("with_decode", [False, True])
def test_batch_shares_headroom_across_planned_requests(scheduler, with_decode):
    cache = scheduler.cache
    scheduler.token_budget = 64
    batch = [request("a", 32), request("b", 32)]
    if with_decode:
        batch.insert(0, request("decode", 16, since_token_ms=1))
        cache.reserve("decode", 16)
    cache.reserve("peer", (14 - int(with_decode)) * 16)
    assert cache.free_blocks == 2
    plan = scheduler.plan(batch)
    assert sum(cache.missing_blocks(c.request_id, c.start + len(c.input_ids)) for c in plan) == 2
    assert sum(len(c.input_ids) for c in plan) == (17 if with_decode else 32)
    assert cache.free_blocks == 2


def test_fallback_preserves_fcfs_admission_and_decode_first_chunk_budget(scheduler):
    scheduler.cost.fallback = True
    scheduler.token_budget = 5
    scheduler.prefill_chunk_size = 3
    head = request("head", 80, age_ms=50)
    peer = request("peer", 1)
    assert scheduler.waiting_candidate([head, peer]) is head
    batch = [head, peer, request("decode", 10, since_token_ms=95)]
    baseline = policies.Scheduler("decode_first", 5, 500, 100, 3)
    assert scheduler.plan(batch) == baseline.plan(batch)


def test_victims_count_exclusive_pages_and_require_sufficient_recovery(scheduler):
    cache = scheduler.cache
    shared = request("shared", 32, since_token_ms=1)
    private = request("private", 16, since_token_ms=1)
    cache.reserve("shared", 32)
    cache.attach_prefix("other", cache.tables["shared"])
    cache.reserve("private", 16)
    assert scheduler.victims([shared, private], missing=0, step=10) == []
    assert scheduler.victims([shared, private], missing=1, step=10) == [private]
    assert scheduler.victims([shared, private], missing=2, step=10) == []
    cache.assert_invariants()


def test_victims_balance_checkpoint_replay_deadline_priority_and_cooldown(scheduler):
    a = request("a", 32, since_token_ms=0)
    b = request("b", 48, since_token_ms=0)
    for req in (a, b):
        scheduler.cache.reserve(req.request_id, req.cached_tokens)
    scheduler.checkpoints = SimpleNamespace(match=lambda prompt: 16 if len(prompt) == 48 else 0)
    assert scheduler.victims([a, b], 1, step=10) == [b]
    assert scheduler.victims([a, b], 4, step=10) == [b, a]
    b.last_token_at = NOW - 0.099
    assert scheduler.victims([a, b], 1, step=10) == [a]
    b.last_token_at = NOW
    b.priority = 1
    assert scheduler.victims([a, b], 1, step=10) == [a]
    b.priority = 0
    b.last_preempt_step = 9
    assert scheduler.victims([a, b], 1, step=10) == [a]
    assert scheduler.victims([a, b], 1, step=11) == [b]
