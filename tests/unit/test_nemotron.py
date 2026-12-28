"""Checkpoint-free Nemotron-H validation against its native CPU implementation."""
import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM

from flexengine.execution.state import BatchExecution, ExecutionState
from flexengine.memory.allocator import CacheLayout, PagedKVCache
from flexengine.memory.checkpoints import Checkpoint
from flexengine.memory.hybrid import HybridStateManager
from flexengine.memory.state_pool import StateLayout
from flexengine.models.nemotron import NemotronAdapter
from flexengine.scheduler.policies import Chunk


@pytest.mark.parametrize("pooled", [True, False])
@torch.inference_mode()
def test_nemotron_interleaved_prefill_and_incremental_logits(pooled):
    torch.manual_seed(120)
    cfg = NemotronHConfig(
        layers_block_type=["linear_attention", "mlp", "full_attention", "linear_attention", "mlp"],
        vocab_size=64, hidden_size=32, intermediate_size=48, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, mamba_num_heads=4, mamba_head_dim=8,
        n_groups=2, ssm_state_size=12, chunk_size=4, conv_kernel=4,
    )
    model = NemotronHForCausalLM(cfg)
    adapter = NemotronAdapter(model, "cpu", attention_backend="materialized")
    assert adapter.layers == 1
    layout = StateLayout.from_config(cfg)
    assert layout.layer_indices == (0, 3)
    assert layout.recurrent_shape == (4, 8, 12)
    assert layout.conv_shape == (80, 4)
    cache = PagedKVCache(CacheLayout(adapter.layers, 8, 4, adapter.nkv, adapter.dim), device="cpu")
    batch = BatchExecution(ExecutionState())
    prompts = {"a": [1, 5, 6, 4, 7, 8, 9], "b": [3, 2, 1, 5, 4, 1, 6]}
    manager = HybridStateManager(cache, cfg, capacity=2, backend="pool" if pooled else "reference",
                                 snapshot_capacity=1 if pooled else 0)
    snapshot = None
    for start, end, order in ((0, 2, "ab"), (2, 4, "ba"), (4, 6, "ab"), (6, 7, "ba")):
        chunks = [Chunk(k, prompts[k][start:end], start) for k in order]
        leases = [manager.try_reserve(k, end) for k in order]
        outputs = adapter.forward(chunks, cache, batch)
        for lease in leases:
            manager.commit(lease)
        if pooled and end == 4:
            blocks = tuple(cache.tables["a"])
            cache.retain_block(blocks[0])
            snapshot = Checkpoint(blocks, manager.pool.clone(manager.slots["a"], "checkpoint"), 1.0)
        for k, out in zip(order, outputs, strict=True):
            ids = torch.tensor([prompts[k][:end]])
            expected = model(ids, use_cache=False).logits[0, -1]
            torch.testing.assert_close(out, expected, atol=2e-4, rtol=2e-4)
        manager.assert_invariants()
    for key in prompts:
        manager.release(key)
    if snapshot is not None:
        # The source was advanced and then freed; the snapshot must still
        # refer to its exact four-token state across divergent branches.
        for token in (14, 15):
            manager.restore("branch", snapshot)
            lease = manager.try_reserve("branch", 5)
            out = adapter.forward([Chunk("branch", [token], 4)], cache, batch)[0]
            manager.commit(lease)
            ids = torch.tensor([prompts["a"][:4] + [token]])
            expected = model(ids, use_cache=False).logits[0, -1]
            torch.testing.assert_close(out, expected, atol=2e-4, rtol=2e-4)
            manager.release("branch")
        cache.release_block(snapshot.blocks[0])
        manager.pool.retire(snapshot.slot)
        assert manager.pool.free_slots == 3
    manager.assert_invariants()
    assert not cache.used_blocks
