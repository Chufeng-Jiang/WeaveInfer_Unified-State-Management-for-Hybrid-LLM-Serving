"""CPU safety checks for packed prefill plans and deadline admission."""
from types import SimpleNamespace

import pytest
import torch

from flexengine.core.config import EngineConfig
from flexengine.execution.capabilities import ExecutionCapabilities
from flexengine.memory.allocator import CacheLayout, PagedKVCache
from flexengine.models.linear_state import pack_rows
from flexengine.scheduler.policies import Chunk
from flexengine.scheduler.state_aware import StateAwareScheduler
from flexengine.serving.cli.server import apply_args, build_parser


def _batch():
    cache = PagedKVCache(CacheLayout(1, 9, 4, 1, 2))
    cache.tables.update(x=[8, 3, 5], y=[2], z=[8, 4])
    cache.refs[:] = [0, 0, 1, 1, 1, 1, 0, 0, 2]
    chunks = [Chunk("x", [1, 2, 3], 7), Chunk("y", [1, 2], 0), Chunk("z", [2], 4)]
    states = [SimpleNamespace(slot=SimpleNamespace(id=n), has_previous_state=lambda n=n: n != 3)
              for n in (7, 3, 1)]
    return chunks, states, cache


def test_packed_table_tracks_reordered_rows_and_shared_read_only_prefix():
    rows, meta, tables, active, ends = pack_rows(*_batch())
    assert rows.tolist() == [[0, 3, 7, 1], [3, 2, 3, 0], [5, 1, 1, 1]]
    assert meta.tolist() == [[0, 7, 1]] * 3 + [[3, 3, 0]] * 2 + [[5, 1, 1]]
    assert tables[:, :3].tolist() == [[8, 3, 5]] * 3 + [[2, 0, 0]] * 2 + [[8, 4, 0]]
    assert not tables[:, 3:].any()
    assert active.tolist() == [True] * 6 and active.dtype == torch.bool
    assert ends.tolist() == [2, 4, 5]


def test_invalid_packed_writes_are_rejected_before_gpu_launch():
    chunks, states, cache = _batch()
    with pytest.raises(ValueError, match="duplicate"):
        pack_rows(chunks, [states[0], states[1], states[0]], cache)
    with pytest.raises(ValueError, match="history"):
        pack_rows(chunks, list(reversed(states[0:2])) + states[2:], cache)
    with pytest.raises(ValueError, match="range"):
        pack_rows([Chunk("x", [1, 2], 11)], states[:1], cache)
    cache.refs[5] = 2
    with pytest.raises(RuntimeError, match="shared"):
        pack_rows(chunks, states, cache)


def test_packed_admission_keeps_p95_guard_and_tight_itl_cap():
    cfg = EngineConfig(itl_slo_ms=200, prefill_chunk_size=256, max_model_len=2048)
    cache = PagedKVCache(CacheLayout(1, 64, 16, 1, 2))
    features = ExecutionCapabilities(packed_prefill=True)
    cost = SimpleNamespace(family="qwen3_5_text", weights=16 * 2**30,
                           estimate=lambda p, *_: SimpleNamespace(confidence=0., p95_ms=2 * p))
    planner = StateAwareScheduler(cfg, cost, cache, None, capabilities=features)
    assert planner._cap(14, 190) == 128
    assert planner._cap(14, 100) == 64
    assert planner._cap(14, 35) == 32
    assert planner._fit(128, 0, 14, 512, 15, 190, False) == 64
    assert not planner._fit(128, 0, 14, 512, 15, 15, False)
    planner = StateAwareScheduler(cfg, cost, cache, None, capabilities=ExecutionCapabilities())
    assert planner._cap(14, 190) == 64


def test_packed_prefill_is_opt_in_and_reversible(monkeypatch):
    import os

    monkeypatch.setattr(os, "environ", {})
    assert not EngineConfig.from_env().packed_prefill
    for flag, expected in (("--packed-prefill", True), ("--no-packed-prefill", False)):
        apply_args(build_parser().parse_args([flag]))
        assert EngineConfig.from_env().packed_prefill is expected
