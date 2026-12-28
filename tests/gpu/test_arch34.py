"""Slot-indexed decode on small accelerator-resident Nemotron and OLMo models."""
import gc
import os
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from weaveinfer.core.config import EngineConfig
from weaveinfer.execution.state import BatchExecution, ExecutionState
from weaveinfer.memory.allocator import CacheLayout, PagedKVCache
from weaveinfer.memory.state_pool import StateLayout, StatePool
from weaveinfer.models.linear_state import LinearState
from weaveinfer.scheduler.policies import Chunk

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton decode requires CUDA"),
]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_mamba_selective_update_rectangular_tail_and_inactive_lanes(dtype):
    pytest.importorskip("triton")
    from weaveinfer.kernels.mamba.hybrid_mamba import selective_update

    torch.manual_seed(299)
    device = "cuda"
    heads, dim, groups, size = 4, 21, 2, 17

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=dtype)

    mixer = SimpleNamespace(num_heads=heads, head_dim=dim, n_groups=groups, ssm_state_size=size,
                            A_log=rand(heads), D=rand(heads), dt_bias=rand(heads))
    slots = torch.tensor([5, 1, 3, -1], device=device)
    active = slots >= 0
    pool = torch.randn(6, 3, heads, dim, size, device=device)
    before = pool.clone()
    packed = rand(4, heads * dim + 2 * groups * size + heads)
    xbc, dt = packed[:, :-heads], packed[:, -heads:]
    out = selective_update(mixer, xbc, dt, pool, slots, 1, active)

    idx = slots[:3]
    x, b, c = xbc[:3].split([heads * dim, groups * size, groups * size], dim=1)
    x = x.view(-1, heads, dim)
    b, c = [z.view(-1, groups, size).repeat_interleave(heads // groups, 1) for z in (b, c)]
    delta = F.softplus(dt[:3] + mixer.dt_bias)
    decay = torch.exp(-delta.float() * mixer.A_log.float().exp())[..., None, None]
    state = before[idx, 1] * decay + (delta[..., None] * b)[:, :, None, :] * x[..., None]
    expected = (state.to(dtype).float() * c.float()[:, :, None, :]).sum(-1).to(dtype) + x * mixer.D[:, None]
    torch.testing.assert_close(pool[idx, 1], state, atol=2e-5, rtol=2e-5)
    tol = 3e-5 if dtype == torch.float32 else 0.04
    torch.testing.assert_close(out[:3], expected.flatten(1), atol=tol, rtol=tol)
    assert torch.count_nonzero(out[-1]) == 0
    before[idx, 1] = pool[idx, 1]
    assert torch.equal(pool, before)


def _tiny_model(family):
    common = {
        "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96, "num_attention_heads": 4,
        "num_key_value_heads": 2, "pad_token_id": 0, "eos_token_id": 2,
    }
    if family == "olmo":
        from transformers import OlmoHybridConfig, OlmoHybridForCausalLM

        from weaveinfer.models.olmo import OlmoAdapter

        cfg = OlmoHybridConfig(
            **common, num_hidden_layers=4, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=16, linear_allow_neg_eigval=True,
            layer_types=["linear_attention", "full_attention", "linear_attention", "full_attention"],
            rope_parameters={"rope_theta": None},
        )
        model = OlmoHybridForCausalLM(cfg)
        adapter = OlmoAdapter
    else:
        from transformers import NemotronHConfig, NemotronHForCausalLM

        from weaveinfer.models.nemotron import NemotronAdapter

        cfg = NemotronHConfig(
            **common, layers_block_type=["linear_attention", "mlp", "full_attention", "linear_attention", "mlp"],
            head_dim=16, mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=12,
            chunk_size=4, conv_kernel=4, use_conv_bias=True,
        )
        model = NemotronHForCausalLM(cfg)
        adapter = NemotronAdapter
    return adapter(model.to(device="cuda", dtype=torch.bfloat16), "cuda", attention_backend="triton")


@pytest.mark.parametrize("family", ["olmo", "nemotron"])
@torch.inference_mode()
def test_arch_slot_decode_reordered_mixed_rows_match_native(family):
    pytest.importorskip("triton")
    torch.manual_seed(74)
    adapter = _tiny_model(family)
    layout = CacheLayout(adapter.layers, 16, 16, adapter.nkv, adapter.dim)
    caches = []
    executions = []
    for fast in (False, True):
        cache = PagedKVCache(layout, device="cuda", dtype=torch.bfloat16)
        config = EngineConfig(attention_backend="triton", hybrid_kernels=fast)
        executions.append(ExecutionState.from_config(config, adapter))
        pool = cache.state_pool = StatePool(StateLayout.from_config(adapter.config), 5, "cuda", torch.bfloat16)
        pool.conv.fill_(1)
        pool.recurrent.fill_(2)
        # Ensure state slots are neither in request order nor contiguous.
        for key in ("dormant", "a", "unused", "c", "b"):
            slot = pool.acquire(key)
            if key in ("a", "b", "c"):
                cache.reserve(key, 14)
                cache.recurrent[key] = LinearState(pool, slot)
        caches.append(cache)
    reference, candidate = executions
    for step, batch in enumerate((
        [Chunk("a", [1, 3, 7], 0), Chunk("b", [5, 4], 0), Chunk("c", [8, 7, 6, 3], 0)],
        [Chunk("b", [11], 2), Chunk("a", [12], 3), Chunk("c", [13, 14], 4)],
        [Chunk("c", [15], 6), Chunk("a", [16], 4), Chunk("b", [17], 3)],
        [Chunk("a", [18], 5)],
    )):
        rows = (0, 1) if step == 1 else None
        expected, actual = (
            adapter.forward(batch, cache, BatchExecution(execution, rows))
            for cache, execution in zip(caches, executions, strict=True)
        )
        assert len(actual) == len(expected) == len(batch)
        assert candidate.hybrid_kernel_steps == step
        for i, (x, y) in enumerate(zip(expected, actual, strict=True)):
            if step == 1 and i == 2:
                assert x is None and y is None
            else:
                assert F.cosine_similarity(x.float(), y.float(), dim=0) > 0.995
        for name in ("conv", "recurrent"):
            a, b = (getattr(cache.state_pool, name) for cache in caches)
            assert torch.equal(a[[0, 2]], b[[0, 2]])
            for row in (1, 3, 4):
                assert F.cosine_similarity(a[row].float().flatten(), b[row].float().flatten(), dim=0) > 0.99
    assert candidate.batched_decode_steps == 2 and candidate.mixed_decode_steps == 1
    assert reference.hybrid_kernel_steps == 0
    with pytest.raises(ValueError, match="duplicate"):
        adapter.forward([Chunk("a", [1], 6)] * 2, caches[1], BatchExecution(candidate))


def _leased_forward(adapter, manager, chunks, execution):
    leases = [manager.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
    logits = adapter.forward(chunks, manager.cache, BatchExecution(execution))
    for lease in leases:
        manager.commit(lease)
    manager.assert_invariants()
    assert not manager.pending
    return torch.stack(logits)


@pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_CROSS_ARCH_TESTS") != "1", reason="requires real cross-architecture weights")
@pytest.mark.parametrize("model", ["allenai/Olmo-Hybrid-7B", "nvidia/NVIDIA-Nemotron-Nano-9B-v2"])
@torch.inference_mode()
def test_real_slot_kernel_against_native(model):
    """One set of weights, two pools. Force the same tokens after every comparison."""
    from weaveinfer.memory.hybrid import HybridStateManager
    from weaveinfer.models.registry import load_adapter
    from weaveinfer.models.revisions import MODEL_REVISIONS

    gc.collect()
    torch.cuda.empty_cache()
    adapter = load_adapter(model, device="cuda:0", dtype="bfloat16", revision=MODEL_REVISIONS[model],
                           attention_backend="triton", rmsnorm_backend="torch")
    layout = CacheLayout(adapter.layers, 16, 16, adapter.nkv, adapter.dim)
    managers = []
    executions = []
    for fast in (False, True):
        cache = PagedKVCache(layout, adapter.device, torch.bfloat16)
        config = EngineConfig(attention_backend="triton", hybrid_kernels=fast)
        executions.append(ExecutionState.from_config(config, adapter))
        managers.append(HybridStateManager(cache, adapter.config, capacity=3))

    a, b, c = "numbers", "days", "letters"
    prompts = {
        a: "1, 2, 3, 4, 5,",
        b: "Monday, Tuesday, Wednesday, Thursday,",
        c: "The letters of the English alphabet are A, B, C, D, E,",
    }
    tokens = {k: adapter.tokenizer.encode(v, add_special_tokens=False) for k, v in prompts.items()}
    front = [Chunk(k, tokens[k], 0) for k in (a, b)]
    try:
        expected, current = (
            _leased_forward(adapter, manager, front, execution)
            for manager, execution in zip(managers, executions, strict=True)
        )
        torch.testing.assert_close(current, expected, atol=0, rtol=0)
        next_ids = dict(zip((a, b), expected.argmax(-1).tolist(), strict=True))
        similarities, matches, confident_misses = [], [], []
        for order in ((b, a, c), (c, a, b), (a, b, c), (b, c, a)):
            # The first iteration appends a fresh prefill after the two cached rows.
            batch = []
            for key in order:
                if key in next_ids:
                    batch.append(Chunk(key, [next_ids[key]], len(tokens[key])))
                    tokens[key].append(next_ids[key])
                else:
                    batch.append(Chunk(key, tokens[key].copy(), 0))
            expected, current = (
                _leased_forward(adapter, manager, batch, execution)
                for manager, execution in zip(managers, executions, strict=True)
            )
            next_ids = dict(zip(order, expected.argmax(-1).tolist(), strict=True))
            similarities.append(F.cosine_similarity(expected.float(), current.float(), dim=-1))
            agree = expected.argmax(-1) == current.argmax(-1)
            matches.append(agree)
            # BF16 can reorder nearly tied logits. Never accept a disagreement
            # on a prediction separated from its runner-up by a full logit.
            best = torch.topk(expected.float(), 2, dim=-1).values
            confident_misses.append((~agree) & (best[:, 0] - best[:, 1] >= 1.0))

        state_cos = {}
        for field in ("conv", "recurrent"):
            ref, actual = (getattr(manager.pool, field) for manager in managers)
            # Compare every slot separately, including the formerly fresh mixed row.
            state_cos[field] = F.cosine_similarity(ref.float().flatten(1), actual.float().flatten(1), dim=1).min().item()
        min_logit = torch.cat(similarities).min().item()
        match = torch.cat(matches)
        print(model, "slot_vs_native", "top1", int(match.sum()), "/", match.numel(),
              "min_logits_cos", min_logit, "min_state_cos", state_cos, flush=True)
        assert executions[0].hybrid_kernel_steps == 0
        assert executions[1].hybrid_kernel_steps == 4
        assert executions[1].mixed_decode_steps == 1
        assert min_logit > 0.98 and min(state_cos.values()) > 0.98
        assert int(match.sum()) >= 11 and not torch.cat(confident_misses).any()
    finally:
        for manager in managers:
            for key in list(manager.cache.recurrent):
                manager.release(key)
            torch.cuda.synchronize()
            manager.pool.reap()
            manager.assert_invariants()
            assert manager.pool.free_slots == manager.pool.capacity
            assert manager.cache.used_blocks == 0 and not manager.pending


@pytest.mark.parametrize("family", ["olmo", "nemotron"])
@torch.inference_mode()
def test_arch_graph_replays_dynamic_mapping_and_masks_padding(family):
    pytest.importorskip("triton")
    from weaveinfer.execution.graphs.hybrid_graph import HybridGraphs

    torch.manual_seed(188)
    adapter = _tiny_model(family)
    config = EngineConfig(max_num_seqs=3, hybrid_state_slots=3, max_model_len=64, kv_block_size=16,
                          kv_num_blocks=12, cuda_graph=True, attention_backend="triton", hybrid_kernels=True)
    caches = []
    executions = []
    for _ in range(2):
        layout = CacheLayout(adapter.layers, 12, 16, adapter.nkv, adapter.dim)
        cache = PagedKVCache(layout, device="cuda:0", dtype=torch.bfloat16)
        pool = cache.state_pool = StatePool(StateLayout.from_config(adapter.config), 3, "cuda:0", torch.bfloat16)
        execution = ExecutionState.from_config(config, adapter)
        executions.append(execution)
        cache.k.zero_()
        cache.v.zero_()
        chunks = []
        for i, key in enumerate("abc"):
            cache.reserve(key, 20)
            cache.recurrent[key] = LinearState(pool, pool.acquire(key))
            chunks.append(Chunk(key, [i + 1] * (14 + i), 0))
        adapter.forward(chunks, cache, BatchExecution(execution))
        caches.append(cache)
    eager, recorded = caches

    def storage(cache):
        return cache.k, cache.v, cache.state_pool.conv, cache.state_pool.recurrent

    # Warm-up and capture should be no-ops on both pools, even with live requests.
    graphs = HybridGraphs(adapter, recorded, config, executions[1])
    assert graphs.buckets == (1, 2, 4)
    for x, y in zip(storage(eager), storage(recorded), strict=True):
        assert torch.equal(x, y)
    starts = dict(zip("abc", [14, 15, 16], strict=True))
    for step, order in enumerate(("cab", "bca", "ca", "a")):
        chunks = [Chunk(key, [step + j + 30], starts[key]) for j, key in enumerate(order)]
        lhs = torch.stack(adapter.forward(chunks, eager, BatchExecution(executions[0])))
        rhs = torch.stack(graphs.forward(chunks))
        assert F.cosine_similarity(lhs.float(), rhs.float(), dim=1).min() > 0.995
        for key in order:
            starts[key] += 1
        # Page zero, token zero is both a valid prompt and the default location
        # in the inactive fourth row. A missing scatter mask corrupts it.
        for x, y in zip(storage(eager), storage(recorded), strict=True):
            torch.testing.assert_close(x, y, atol=1e-2, rtol=1e-2)
    assert graphs.stats()["replays"] == 4 and graphs.stats()["padded_slots"] == 2
