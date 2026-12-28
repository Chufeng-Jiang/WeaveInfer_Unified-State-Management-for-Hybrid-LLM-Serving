"""CPU contracts for path selection, execution state lifetime and adapter dispatch."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from flexengine.core.config import EngineConfig
from flexengine.core.request import Request
from flexengine.execution.capabilities import ExecutionCapabilities, can_pack_batch
from flexengine.execution.executor import ModelExecutor
from flexengine.execution.state import BatchExecution, ExecutionState
from flexengine.memory.allocator import CacheLayout, PagedKVCache
from flexengine.models.projection import project_rows
from flexengine.scheduler.cost_model.model import ArchitectureCost
from flexengine.scheduler.policies import Chunk
from flexengine.scheduler.state_aware import StateAwareScheduler


def qwen_config(**changes):
    defaults = {
        "model_type": "qwen3_5_text",
        "hidden_size": 2560,
        "hidden_act": "silu",
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
    }
    return SimpleNamespace(**{**defaults, **changes})


def packed_config(**changes):
    return replace(EngineConfig(attention_backend="triton", packed_prefill=True, hybrid_kernels=True), **changes)


@pytest.mark.parametrize("context, allowed", [(2048, True), (2049, False), (2176, False)])
def test_long_service_context_preserves_per_batch_eligibility(context, allowed):
    config = packed_config(max_model_len=context)
    adapter = SimpleNamespace(device="cuda:0", hybrid=True, config=qwen_config())
    state = ExecutionState.from_config(config, adapter)  # Device metadata only.
    cache = PagedKVCache(CacheLayout(1, 4, 4, 1, 2))
    cost = SimpleNamespace(family=adapter.config.model_type, weights=8 * 2**30)
    planner = StateAwareScheduler(config, cost, cache, None, capabilities=state.capabilities)
    assert planner.packed == planner.grouped == allowed
    assert planner._cap(14, 190) == (128 if allowed else 64)
    assert can_pack_batch(state.capabilities, [Chunk("a", [2, 3], 2046)], [2])
    assert not can_pack_batch(state.capabilities, [Chunk("a", [2, 3], 2047)], [2])


@pytest.mark.parametrize(
    "starts,lengths,grouped,expected",
    [
        ([0, 0], [2048, 2048], True, True),
        ([1, 0, 0], [1, 2048, 2048], True, False),
        ([9, 9], [1, 1], False, False),
        ([9, 0], [1, 2], True, True),
        ([0, 0], [1, 2], True, False),
        ([0, 9], [2, 1], True, False),
        ([0, 9], [2, 1], False, True),
    ],
)
def test_packed_token_budget_and_singletons(starts, lengths, grouped, expected):
    features = ExecutionCapabilities.resolve(
        packed_config(packed_numerics="grouped" if grouped else "fast"), qwen_config(), cuda=True
    )
    chunks = [Chunk(str(i), [5] * size, starts[i]) for i, size in enumerate(lengths)]
    assert can_pack_batch(features, chunks, lengths) is expected


@pytest.mark.parametrize(
    "family, attrs, options, slots, packed, grouped",
    [
        ("qwen3_5_text", {}, {}, True, True, True),
        ("qwen3_5_text", {"hidden_size": 4096}, {}, True, True, False),
        ("qwen3_5_text", {"linear_key_head_dim": 80}, {}, True, False, False),
        ("qwen3_5_text", {"hidden_act": "gelu"}, {}, False, False, False),
        ("qwen3_5_text", {}, {"hybrid_state_backend": "reference"}, False, False, False),
        ("qwen3_5_text", {}, {"batched_decode": False}, False, False, False),
        ("olmo_hybrid", {}, {}, True, False, False),
        ("nemotron_h", {"mamba_hidden_act": "swish"}, {}, True, False, False),
        ("nemotron_h", {"mamba_hidden_act": "gelu"}, {}, False, False, False),
        ("qwen3", {}, {}, False, False, False),
    ],
)
def test_cost_and_runtime_share_capabilities(family, attrs, options, slots, packed, grouped):
    config = packed_config(**options)
    adapter = SimpleNamespace(device="cuda:0", config=qwen_config(model_type=family, **attrs), hybrid=family != "qwen3")
    features = ExecutionState.from_config(config, adapter).capabilities
    assert (features.direct_slots, features.packed_prefill, features.grouped_prefill) == (slots, packed, grouped)
    # An explicitly supplied plan takes precedence over the offline CPU metadata.
    adapter.device = "cpu"
    adapter.model = torch.nn.Linear(1, 1)
    assert not ExecutionState.from_config(config, adapter).capabilities.hybrid_kernels
    cost = ArchitectureCost(adapter, 4096, 128)
    cost.configure(config, capabilities=features)
    assert cost.operators.direct_slots == slots
    assert cost.operators.grouped_prefill == grouped
    assert cost.operators.packed_prefill == (packed and not grouped)


@pytest.mark.parametrize("family", ["qwen3_5_text", "olmo_hybrid", "nemotron_h"])
def test_unavailable_slot_kernels_never_override_adapter_fallback(family):
    config = packed_config()
    adapter = SimpleNamespace(
        device="cuda:0", hybrid=True, attention_backend="triton",
        config=qwen_config(model_type=family, hidden_act="gelu", mamba_hidden_act="gelu"),
    )
    features = ExecutionState.from_config(config, adapter).capabilities
    # Only Qwen has a native gather/scatter path when its activation rules out the slot kernel.
    assert features.batch_linear == (family == "qwen3_5_text")
    assert not features.direct_slots and not features.packed_prefill and not features.grouped_prefill
    adapter.config = qwen_config(model_type=family)
    adapter.attention_backend = "materialized"
    features = ExecutionState.from_config(config, adapter).capabilities
    assert not features.batch_linear and not features.direct_slots and not features.hybrid_kernels
    assert not can_pack_batch(features, [Chunk("a", [1, 2], 0)], [2])


def test_graphs_counters_and_capabilities_are_engine_local():
    execution = ExecutionState(ExecutionCapabilities(batched_decode=False))
    peer = ExecutionState()
    execution.chunk_graphs[64] = SimpleNamespace(replays=3)
    execution.batched_decode_steps = 4
    assert execution.stats()["chunk_graph_replays"] == 3
    assert not execution.capabilities.batched_decode and execution.batched_decode_steps == 4
    assert peer.capabilities.batched_decode and all(n == 0 for n in peer.stats().values())
    cache = PagedKVCache(CacheLayout(1, 4, 4, 1, 2))
    for field in ("execution", "capabilities", "chunk_graphs", "sampling_rows", *execution.stats()):
        assert not hasattr(cache, field)


def test_projection_uses_only_the_supplied_batch():
    state, peer = ExecutionState(), ExecutionState()
    hidden = torch.tensor([[1], [2]])
    for rows, expected in [((1,), [None, 2]), ((), [None, None]), (None, [1, 2])]:
        batch = BatchExecution(state, rows)
        out = project_rows(hidden, torch.arange(2), torch.neg, torch.neg, batch)
        assert [v.item() if v is not None else None for v in out] == expected
    assert state.projected_rows == state.skipped_rows == 3
    assert peer.projected_rows == peer.skipped_rows == 0


def test_failed_forward_is_not_retried_and_cannot_leak_row_selection(conf):
    cache = PagedKVCache(CacheLayout(1, 4, 4, 1, 2))
    state = ExecutionState()
    batches = []

    def failing(chunks, kv, batch):
        batches.append(batch)
        assert kv is cache and batch.state is state
        raise TypeError("in-place update failed")

    executor = ModelExecutor(SimpleNamespace(forward=failing), conf, cache, state)
    running = {"a": Request("a", [1, 2], 1)}
    with pytest.raises(TypeError, match="in-place"):
        executor.execute([Chunk("a", [1], 0)], running, 1)
    assert len(batches) == 1 and batches[0].sampling_rows == ()
    with pytest.raises(TypeError, match="in-place"):
        executor.execute([Chunk("a", [1, 2], 0)], running, 2)
    assert len(batches) == 2 and batches[1].sampling_rows is None
    assert batches[0].sampling_rows == ()
    assert not hasattr(cache, "sampling_rows") and not hasattr(state, "sampling_rows")
