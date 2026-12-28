"""Model-aware scheduling, bounded progress and private decode page tests."""

from dataclasses import replace
from time import monotonic

import pytest
import torch

from weaveinfer.core.request import Request
from weaveinfer.execution.capabilities import ExecutionCapabilities
from weaveinfer.memory.allocator import CacheLayout, PagedKVCache
from weaveinfer.models.qwen.adapter import QwenAdapter
from weaveinfer.scheduler.cost_model.model import ArchitectureCost, CostEstimate
from weaveinfer.scheduler.policies import Chunk
from weaveinfer.scheduler.state_aware import StateAwareScheduler


def _make(conf, gib, family="qwen3_5_text"):
    from conftest import TinyAdapter

    cost = ArchitectureCost(TinyAdapter(), 32768, 51904512)
    cost.family = family
    cost.weights = gib * 2**30
    config = replace(
        conf,
        scheduler_policy="auto",
        policy_window=1,
        policy_min_dwell=1,
        max_num_batched_tokens=512,
        prefill_chunk_size=256,
    )
    cache = PagedKVCache(CacheLayout(1, 64, 16, 1, 4), "cpu", torch.float32)
    return StateAwareScheduler(config, cost, cache, None, capabilities=ExecutionCapabilities())


def _streams(n, elapsed=0):
    return [
        Request(str(i), [2], 8, cached_tokens=1, generated_ids=[3], last_token_at=monotonic() - elapsed)
        for i in range(n)
    ]


@pytest.mark.parametrize("gib,mode,cap,reserve", [(8, "state_aware", 256, 64), (17, "decode_first", 128, 32)])
def test_profile_backlog_and_pressure_precedence(conf, gib, mode, cap, reserve):
    scheduler = _make(conf, gib)
    decodes, waiting = _streams(2), [Request("f", [3] * 270, 16)]
    for _ in range(2):
        scheduler.begin_step(decodes, waiting)
    assert scheduler.mode == mode
    assert scheduler.stats()["prefill_reserve"] == reserve
    assert scheduler._cap(2, 200) == cap and scheduler._cap(2, 20) == 32
    scheduler.cache.reserve("other", 900)
    scheduler.begin_step(decodes, waiting)
    assert scheduler.mode == "memory_aware"
    scheduler.begin_step(_streams(2, 0.19), waiting)
    assert scheduler.mode == "slo_aware"
    scheduler.cost.fallback = True
    scheduler.begin_step(decodes, waiting)
    assert scheduler.mode == "decode_first" and scheduler.stats()["fallback"]


@pytest.mark.parametrize("gib,steps,reserve", [(8, 3, 64), (17, 5, 32)])
def test_spare_prefill_budget_clears_prediction_debt(conf, monkeypatch, gib, steps, reserve):
    scheduler = _make(conf, gib)
    monkeypatch.setattr(scheduler.cost, "estimate", lambda *args: CostEstimate(40, 500, 0))
    fill = Request("fill", [1] * 192, 2)
    requests = [*_streams(3), fill]
    for _ in range(steps):
        assert len(scheduler.plan(requests)) == 3
    chunks = scheduler.plan(requests)
    assert {c.request_id for c in chunks} == {"0", "1", "2", "fill"}
    assert len(chunks[-1].input_ids) == reserve
    assert scheduler.deferred_steps == 0 and scheduler.stats()["reserved_steps"] == 1
    assert scheduler.stats()["reserved_tokens"] == reserve
    assert scheduler.cache.used_blocks == 0


def test_age_reservation_yields_to_itl_and_never_takes_decode_budget(conf, monkeypatch):
    scheduler = _make(conf, 8)
    monkeypatch.setattr(scheduler.cost, "estimate", lambda *args: CostEstimate(40, 500, 0))
    fill = Request("aged", [1] * 200, 8, arrived=monotonic() - 0.7)
    scheduler.token_budget = 6
    assert len(scheduler.plan(_streams(2, 0.15) + [fill])) == 2
    assert not scheduler.reserved_steps
    chunks = scheduler.plan(_streams(2) + [Request("later", [2], 2), fill])
    assert len(chunks) == 3 and chunks[-1].request_id == "aged"
    assert len(chunks[-1].input_ids) == 4
    assert scheduler.reserved_tokens == 4
    scheduler.token_budget = 2
    assert {c.request_id for c in scheduler.plan(_streams(2) + [fill])} == {"0", "1"}
    assert scheduler.reserved_tokens == 4
    assert _make(conf, 8, "olmo_hybrid").stats()["prefill_reserve"] == 0


def test_decode_page_table_keeps_row_order_checks_shared_pages_and_bounds(conf):
    scheduler = _make(conf, 8)
    cache = scheduler.cache
    cache.reserve("a", 17)
    cache.attach_prefix("b", cache.tables["a"][:1])
    cache.reserve("b", 33)
    adapter = QwenAdapter.__new__(QwenAdapter)
    adapter.device = torch.device("cpu")
    table, blocks, offsets, active = adapter._decode_pages([Chunk("b", [1], 32), Chunk("a", [2], 18)], cache)
    assert table[0, :3].tolist() == cache.tables["b"]
    assert table[1, :2].tolist() == cache.tables["a"]
    assert blocks.tolist() == [cache.tables["b"][2], cache.tables["a"][1]]
    assert offsets.tolist() == [0, 2] and active.all()
    assert adapter._decode_pages([Chunk("a", [1], 16)], cache)[0].stride(0) == table.stride(0)
    with pytest.raises(RuntimeError, match="shared immutable"):
        adapter._decode_pages([Chunk("a", [2], 1)], cache)
    with pytest.raises(IndexError, match="not reserved"):
        adapter._decode_pages([Chunk("a", [2], 32)], cache)
    values = torch.zeros(2, 1, 4)
    with pytest.raises(RuntimeError, match="shared immutable"):
        cache.write(0, "a", 15, values, values)
    cache.write(0, "a", 16, values, values)
    cache.assert_invariants()


def test_cli_can_disable_batched_execution_per_engine(conf, monkeypatch):
    from conftest import TinyAdapter

    from weaveinfer.core.config import EngineConfig
    from weaveinfer.engine.runtime import Engine
    from weaveinfer.serving.cli.server import apply_args, build_parser

    monkeypatch.setenv("WEAVEINFER_BATCHED_DECODE", "true")
    assert EngineConfig.from_env().batched_decode
    apply_args(build_parser().parse_args(["--no-batched-decode"]))
    cfg = EngineConfig.from_env()
    assert not cfg.batched_decode
    adapter = TinyAdapter()
    first = Engine(replace(conf, batched_decode=cfg.batched_decode), adapter)
    second = Engine(conf, adapter)
    try:
        assert not first.execution.capabilities.batched_decode
        assert second.execution.capabilities.batched_decode
        first.execution.batched_decode_steps = 5
        first.execution.mixed_decode_steps = 2
        assert first.snapshot()["mixed_decode_steps"] == 2
        assert second.snapshot()["batched_decode_steps"] == 0
    finally:
        first.stop()
        second.stop()


@pytest.mark.parametrize(
    "family,gib,confidence,expected_rows",
    [
        ("qwen3_5_text", 8, 0.05, 4),
        ("qwen3_5_text", 17, 0.05, 4),
        ("qwen3_5_text", 17, 0.95, 5),
        ("olmo_hybrid", 17, 0.05, 5),
    ],
)
def test_sparse_mixed_estimate_accounts_for_private_prefill_pass(
    conf, monkeypatch, family, gib, confidence, expected_rows
):
    scheduler = _make(conf, gib, family)
    scheduler.itl_ms = 200

    def estimate(prefill, decode, context, sequences):
        # A third private mixer pass may exceed the remaining 200 ms.
        if not decode:
            return CostEstimate(50, 60, 1)
        return CostEstimate(130, 150, confidence)

    monkeypatch.setattr(scheduler.cost, "estimate", estimate)
    fills = [Request(f"p{i}", [3] * 32, 8) for i in range(3)]
    chunks = scheduler.plan(_streams(2) + fills)
    assert len(chunks) == expected_rows
    assert {row.request_id for row in chunks[:2]} == {"0", "1"}
    assert len(scheduler.plan(_streams(1) + fills)) == 4
    assert len(scheduler.plan(fills)) == 3
