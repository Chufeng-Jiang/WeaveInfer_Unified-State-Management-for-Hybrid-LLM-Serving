"""Opt-in Qwen3.5 state parity. Both engines share one GPU-resident checkpoint."""
import gc
import os
from dataclasses import replace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.engine.runtime import Engine
from weaveinfer.execution.state import BatchExecution
from weaveinfer.models.qwen.adapter import QwenAdapter
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.scheduler.policies import Chunk

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_HYBRID_TESTS") != "1", reason="real hybrid weights disabled"),
]


def _forward(engine, chunks):
    state = engine.hybrid_state
    leases = [state.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
    logits = engine.adapter.forward(chunks, engine.cache, BatchExecution(engine.execution))
    for lease in leases:
        state.commit(lease)
    return torch.stack(logits)


def _state_errors(reference, pooled, keys, addresses):
    """Collect errors on device and check every view, including across slot reuse."""
    pool = pooled.cache.state_pool
    errors = []
    for key in keys:
        expected = reference.cache.recurrent[key]
        actual = pooled.cache.recurrent[key]
        slot = pooled.hybrid_state.slots[key]
        for layer_idx in pool.layout.layer_indices:
            left, right = expected.layers[layer_idx], actual.layers[layer_idx]
            for name, view in zip(("conv_states", "recurrent_states"), pool.views(slot, layer_idx)):
                ref, out = getattr(left, name)[0], getattr(right, name)[0]
                assert (ref.shape, ref.dtype, ref.device) == (out.shape, out.dtype, out.device)
                assert out.is_contiguous() and out.stride() == view.stride()
                assert out.data_ptr() == view.data_ptr()
                identity = slot.id, layer_idx, name
                assert addresses.setdefault(identity, out.data_ptr()) == out.data_ptr()
                errors.append((out - ref).abs().amax().float())
    return torch.stack(errors).amax()


def _compare_batch(reference, pooled, size, addresses):
    # Start below the convolution width. Fill a page in reverse order, then
    # cross the page boundary by decoding the reference's greedy continuation.
    keys = [f"batch-{size}-{i}" for i in range(size)]
    inputs = {key: list(range(offset, offset + 16))
              for key, offset in zip(keys, range(1000 * size, 1016 * size, 16))}
    torch.cuda.reset_peak_memory_stats()
    for start, end, order in ((0, 3, keys), (3, 16, keys[::-1]), (16, 17, keys)):
        chunks = [Chunk(k, inputs[k][start:end], start) for k in order]
        expected = _forward(reference, chunks)
        actual = _forward(pooled, chunks)
        assert pooled.hybrid_state.stats()["active"] == size
        state_error = _state_errors(reference, pooled, keys, addresses)
        logit_error = (actual - expected).abs().amax().float()
        top_ids = expected.argmax(dim=1)
        assert torch.equal(top_ids, actual.argmax(dim=1)), (size, start)
        values = torch.stack((state_error, logit_error)).tolist()
        assert values == [0.0, 0.0], (size, start, values)
        if end == 16:
            for key, token in zip(order, top_ids.tolist()):
                inputs[key].append(token)
    for engine in (reference, pooled):
        for key in reversed(keys):
            engine.hybrid_state.release(key)
        assert not engine.cache.recurrent and not engine.cache.used_blocks
        engine.cache.assert_invariants()
    torch.cuda.synchronize()
    pool = pooled.cache.state_pool
    pool.reap()
    pool.assert_invariants()
    stats = pool.stats()
    assert stats["active"] == stats["pending"] == 0
    assert stats["free"] == 8
    print(pooled.config.model, "batch", size, "exact_logits_and_states", size * 3,
          "paired_peak_mib", round(torch.cuda.max_memory_allocated() / 2**20))


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_real_hybrid_state_parity(model):
    gc.collect()
    torch.cuda.empty_cache()
    revision = MODEL_REVISIONS[model]
    adapter = QwenAdapter.from_pretrained(model, revision=revision, dtype="bfloat16", attention_backend="triton")
    config = EngineConfig(model=model, model_revision=revision, attention_backend="triton",
                          max_num_seqs=8, max_model_len=32, kv_num_blocks=16, trace_steps=False,
                          hybrid_state_backend="pool", hybrid_state_slots=8)
    pooled = Engine(config, adapter)
    reference = Engine(replace(config, hybrid_state_backend="reference"), adapter)
    pool = pooled.cache.state_pool
    assert reference.cache.state_pool is None
    assert len(pool.layout.layer_indices) == 24
    addresses = {}
    try:
        for size in (1, 2, 4, 8):
            _compare_batch(reference, pooled, size, addresses)
        assert len(set(addresses.values())) == 8 * 24 * 2
        assert pool.stats()["peak_active"] == 8
        for name, tensor in (("conv", pool.conv), ("recurrent", pool.recurrent)):
            print(model, name, tuple(tensor.shape), tensor.stride(), tensor.dtype, tensor.device,
                  "storage_bytes", tensor.untyped_storage().nbytes())
    finally:
        pooled.stop()
        reference.stop()
