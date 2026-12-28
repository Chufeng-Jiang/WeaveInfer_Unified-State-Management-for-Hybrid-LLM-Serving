"""CPU-only real decoder layers, no checkpoints or downloads."""
from types import SimpleNamespace

import pytest
import torch

from weaveinfer.execution.state import BatchExecution, ExecutionState
from weaveinfer.memory.allocator import CacheLayout, PagedKVCache
from weaveinfer.memory.state_pool import StateLayout, StatePool
from weaveinfer.models.linear_state import LinearState, gather_linear_states
from weaveinfer.models.olmo import OlmoAdapter
from weaveinfer.models.qwen.adapter import QwenAdapter
from weaveinfer.scheduler.policies import Chunk


@pytest.mark.parametrize("count", [1, 3, 4, 7])
def test_conv_window_keeps_only_tail_and_never_reads_dirty_slot(count):
    pool = StatePool(StateLayout((1, 3), (3, 4), (1, 1, 2)), 1, "cpu", torch.float32)
    pool.conv.fill_(float("nan"))
    pool.recurrent.fill_(float("nan"))
    state = LinearState(pool, pool.acquire("req"))
    assert state.get_conv_state(1) is None
    assert state.get_recurrent_state(1) is None
    data = torch.arange(3 * count).float().view(1, 3, count)
    out = state.update_conv_state(data, 1, conv_kernel_size=4)
    full = torch.nn.functional.pad(data, (max(4 - count, 0), 0))
    torch.testing.assert_close(out, full)
    state.update_recurrent_state(torch.ones(1, 1, 1, 2), 1)
    assert state.has_previous_state(1) and not state.has_previous_state()
    torch.testing.assert_close(state.get_conv_state(1), full[..., -4:])
    more = torch.randn(1, 3, 2)
    out = state.update_conv_state(more, 1, conv_kernel_size=4)
    torch.testing.assert_close(out, torch.cat((full[..., -4:], more), dim=-1))
    torch.testing.assert_close(state.get_conv_state(1), out[..., -4:])
    with pytest.raises(TypeError):
        state.layers[1].conv_states[0] = more
    with pytest.raises(ValueError, match="pool layout"):
        state.update_recurrent_state(torch.ones(1), 1)
    with pytest.raises(IndexError):
        state.get_conv_state(2)
    pool.retire(state.slot)
    recycled = LinearState(pool, pool.acquire("new"))
    with pytest.raises(ValueError):
        state.update_conv_state(data, 1)
    assert not recycled.has_previous_state(1)


def test_unreserved_or_misassigned_state_rejected():
    pool = StatePool(StateLayout((0,), (3, 4), (1, 1, 2)), 1, "cpu", torch.float32)
    cache = SimpleNamespace(state_pool=pool, recurrent={})
    with pytest.raises(RuntimeError, match="reserved"):
        gather_linear_states(None, [Chunk("a", [4], 0)], cache)
    cache.recurrent["a"] = LinearState(pool, pool.acquire("b"))
    with pytest.raises(RuntimeError, match="different request"):
        gather_linear_states(None, [Chunk("a", [4], 0)], cache)


def _tiny_decoder(family):
    from transformers import OlmoHybridConfig, OlmoHybridForCausalLM, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    common = {
        "vocab_size": 64, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 4,
        "num_attention_heads": 4, "num_key_value_heads": 4,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"],
        "pad_token_id": 0, "eos_token_id": 2,
    }
    if family == "qwen":
        config = Qwen3_5TextConfig(**common, head_dim=16, linear_key_head_dim=16, linear_value_head_dim=16,
                                   rope_parameters={"rope_type": "default", "rope_theta": 1e7,
                                                    "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]})
        return QwenAdapter(Qwen3_5ForCausalLM(config), "cpu", attention_backend="materialized")
    config = OlmoHybridConfig(**common, linear_key_head_dim=8, linear_value_head_dim=16,
                              linear_allow_neg_eigval=True, rope_parameters={"rope_theta": None})
    return OlmoAdapter(OlmoHybridForCausalLM(config), "cpu", attention_backend="materialized")


@pytest.mark.parametrize("family", ["qwen", "olmo"])
@torch.inference_mode()
def test_adapter_reorders_chunks_and_preserves_pool_views(family):
    torch.manual_seed(41)
    adapter = _tiny_decoder(family)
    layout = CacheLayout(adapter.layers, 12, 4, adapter.nkv, adapter.dim)
    ref = PagedKVCache(layout, device="cpu")
    pooled = PagedKVCache(layout, device="cpu")
    pooled_batch, ref_batch = BatchExecution(ExecutionState()), BatchExecution(ExecutionState())
    pool = pooled.state_pool = StatePool(StateLayout.from_config(adapter.config), 2, "cpu", torch.float32)
    assert pool.layout.layer_indices == (0, 2)
    prompts = {"a": [1, 2, 3, 4, 5, 6, 7, 8, 9], "b": [9, 4, 7, 2, 3, 4, 5, 1, 2]}
    for key, ids in prompts.items():
        ref.reserve(key, len(ids))
        pooled.reserve(key, len(ids))
        pooled.recurrent[key] = LinearState(pool, pool.acquire(key))

    for start, end, order in [(0, 2, "ab"), (2, 8, "ba"), (8, 9, "ab")]:
        chunks = [Chunk(k, prompts[k][start:end], start) for k in order]
        outputs = adapter.forward(chunks, pooled, pooled_batch)
        dynamic = adapter.forward(chunks, ref, ref_batch)
        for key, got, baseline in zip(order, outputs, dynamic, strict=True):
            expected = adapter.model(torch.tensor([prompts[key][:end]]), use_cache=False).logits[0, -1]
            torch.testing.assert_close(got, expected, atol=2e-4, rtol=2e-4)
            torch.testing.assert_close(got, baseline, atol=0, rtol=0)
            state = pooled.recurrent[key]
            for idx in pool.layout.layer_indices:
                layer = ref.recurrent[key].layers[idx]
                for name, view in zip(("conv_states", "recurrent_states"), pool.views(state.slot, idx), strict=True):
                    value = getattr(state.layers[idx], name)[0]
                    assert value.data_ptr() == view.data_ptr()
                    torch.testing.assert_close(value, getattr(layer, name)[0], atol=0, rtol=0)

@pytest.mark.parametrize("family", ["qwen", "olmo"])
@torch.inference_mode()
def test_snapshot_restores_the_exact_prefix_before_private_decode(family):
    torch.manual_seed(43)
    adapter = _tiny_decoder(family)
    cache = PagedKVCache(CacheLayout(adapter.layers, 8, 4, adapter.nkv, adapter.dim), device="cpu")
    pool = cache.state_pool = StatePool(StateLayout.from_config(adapter.config), 4, "cpu", torch.float32)
    prefix = [1, 2, 3, 4]
    source = pool.acquire("src")
    cache.recurrent["src"] = LinearState(pool, source)
    cache.reserve("src", len(prefix))
    batch = BatchExecution(ExecutionState())
    adapter.forward([Chunk("src", prefix, 0)], cache, batch)
    snapshot = pool.clone(source, "checkpoint")
    saved_conv = pool.conv[snapshot.id].clone()
    saved_recurrent = pool.recurrent[snapshot.id].clone()
    for key in ("a", "b"):
        private = pool.clone(snapshot, key, snapshot=False)
        cache.recurrent[key] = LinearState(pool, private, initialized=True)
        cache.attach_prefix(key, cache.tables["src"])
        cache.reserve(key, 5)
    chunks = [Chunk("b", [5], 4), Chunk("a", [6], 4)]
    for chunk, out in zip(chunks, adapter.forward(chunks, cache, batch), strict=True):
        expected = adapter.model(torch.tensor([prefix + chunk.input_ids]), use_cache=False).logits[0, -1]
        torch.testing.assert_close(out, expected, atol=2e-4, rtol=2e-4)
    torch.testing.assert_close(pool.conv[snapshot.id], saved_conv, atol=0, rtol=0)
    torch.testing.assert_close(pool.recurrent[snapshot.id], saved_recurrent, atol=0, rtol=0)
    for key in ("src", "a", "b"):
        pool.retire(cache.recurrent[key].slot)
        cache.free_request(key)
    pool.retire(snapshot)
    assert not cache.used_blocks and pool.free_slots == 4


@torch.inference_mode()
def test_native_batched_mixer_reorders_rows_and_preserves_pool_isolation():
    from weaveinfer.models.linear_state import run_delta, run_delta_decode

    torch.manual_seed(71)
    adapter = _tiny_decoder("qwen")
    layout = StateLayout.from_config(adapter.config)
    pool = StatePool(layout, 5, "cpu", torch.float32)
    layer = adapter.model.model.layers[0]
    keys = ["r1", "r2", "r3"]
    originals = [LinearState(pool, pool.acquire(key)) for key in keys]
    initial = torch.randn(10, adapter.config.hidden_size)
    run_delta(layer, initial, [7, 3], originals[:2])
    copies = [LinearState(pool, pool.clone(s.slot, key + "-copy", snapshot=False), initialized=True)
              for key, s in zip(keys[:2], originals[:2], strict=True)]
    # The untouched third row must never be read or written by a decode.
    other = pool.views(originals[2].slot, 0)
    for t in other:
        t.fill_(float("nan"))
    for order in ((1, 0), (0, 1), (1, 0)):
        x = torch.randn(2, adapter.config.hidden_size)
        expected = run_delta(layer, x, [1, 1], [originals[i] for i in order])
        batched = run_delta_decode(layer, x, [copies[i] for i in order])
        torch.testing.assert_close(expected, batched, atol=1e-5, rtol=1e-5)
        for i in order:
            for a, b in zip(pool.views(originals[i].slot, 0), pool.views(copies[i].slot, 0), strict=True):
                torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
                assert a.data_ptr() != b.data_ptr()
        assert all(t.isnan().all() for t in other)
