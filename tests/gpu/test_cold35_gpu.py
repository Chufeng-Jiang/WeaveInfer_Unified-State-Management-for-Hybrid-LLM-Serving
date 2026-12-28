"""CUDA stream ownership, compression, staging cancellation and slot reuse."""
import os

import pytest
import torch

from weaveinfer.execution.state import BatchExecution
from weaveinfer.memory.cold import ColdStore
from weaveinfer.memory.state_pool import StateLayout, StatePool

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("dtype", ["fp32", "bf16", "int8"])
def test_async_offload_prefetch_retire_and_stream_handoff(dtype, monkeypatch):
    pool = StatePool(StateLayout((2, 3), (128, 4), (3, 11, 65)), 4, "cuda", torch.bfloat16)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    cold = ColdStore(pool, 1, dtype)
    assert all(t.is_pinned() for t in cold._host)
    conv_addr, state_addr = pool.conv.data_ptr(), pool.recurrent.data_ptr()
    with torch.cuda.stream(producer):
        source = pool.acquire("src")
        pool.validate(source)
        conv = torch.randn_like(pool.conv[0])
        state = torch.randn_like(pool.recurrent[0])
        state[0, :, 0] = 0
        pool.conv[source.id].copy_(conv)
        pool.recurrent[source.id].copy_(state)
        hot = pool.clone(source, "branch")

    def no_sync(*args, **kwargs):
        raise AssertionError("host synchronized in transfer path")

    with monkeypatch.context() as patch:
        for cls in (torch.cuda, torch.cuda.Stream, torch.cuda.Event):
            patch.setattr(cls, "synchronize", no_sync)
        handle = cold.offload(hot)
        assert pool._streams[hot.id] == torch.cuda.current_stream()
        assert pool.retire(hot)
        assert cold.prefetch(handle)
        with torch.cuda.stream(consumer):
            target = pool.acquire("target")
            cold.restore(handle, target)
            # Consumers may use their borrowed views immediately.
            out = pool.conv[target.id].clone(), pool.recurrent[target.id].clone()
            assert pool.retire(target)
        assert cold.drop(handle)
        # Reuse the exact same pinned and staging rows before prior DMA is
        # guaranteed to have drained. Never mutate the source without binding.
        for value in range(1, 12):
            with torch.cuda.stream(producer):
                pool.validate(source)
                pool.conv[source.id].fill_(value)
                pool.recurrent[source.id].fill_(value)
            new = cold.offload(source)
            assert cold.prefetch(new)
            if value != 11:
                assert cold.cancel_prefetch(new) and cold.drop(new)
    with torch.cuda.stream(consumer):
        cold.restore(new, source)
        last = pool.conv[source.id].clone(), pool.recurrent[source.id].clone()
        pool.retire(source)
    cold.clear()
    torch.cuda.synchronize()
    assert torch.equal(conv, out[0])
    if dtype == "int8":
        scales = state.abs().amax(-1, keepdim=True) / 127
        assert ((out[1] - state).abs() <= scales * 0.5001).all()
    else:
        expected = state if dtype == "fp32" else state.bfloat16().float()
        assert torch.equal(out[1], expected)
    assert all((t == 11).all() for t in last)
    assert pool.free_slots == pool.capacity
    stats = cold.stats()
    assert stats["prefetch_hits"] + stats["prefetch_waits"] == stats["restores"] == 2
    assert stats["offloads"] == 12 and stats["cancelled_prefetches"] == 10
    assert stats["h2d_ms"] > 0 and stats["save_ms"] > 0
    assert pool.conv.data_ptr() == conv_addr and pool.recurrent.data_ptr() == state_addr
    pool.assert_invariants()


def _forward(engine, chunks, *, decode=False):
    manager = engine.hybrid_state
    leases = [manager.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
    outputs = engine.graph_manager.forward(chunks) if decode else engine.adapter.forward(chunks, engine.cache, BatchExecution(engine.execution))
    for lease in leases:
        manager.commit(lease)
    return torch.stack(outputs)


def _measure_compression(engine, sequences, prefix, steps):
    """A live control plus three CPU forks share the same immutable KV pages."""
    from types import SimpleNamespace

    from weaveinfer.scheduler.policies import Chunk

    manager = engine.hybrid_state
    pool = manager.pool
    stores = {fmt: ColdStore(pool, 1, fmt) for fmt in ("fp32", "bf16", "int8")}
    keys = ["hot", *stores]
    observed = []
    assert prefix % engine.cache.layout.block_size == 0
    try:
        for ids in sequences:
            assert len(ids) >= prefix + steps + 1
            _forward(engine, [Chunk("hot", ids[:prefix], 0)])
            source = manager.slots["hot"]
            blocks = tuple(engine.cache.tables["hot"])
            for fmt, store in stores.items():
                handle = store.offload(source)
                assert store.prefetch(handle)
                entry = SimpleNamespace(slot=None, cold=handle, blocks=blocks)
                manager.restore(fmt, entry, cold=store)
                assert store.drop(handle)
            pool.validate(source)
            for fmt in stores:
                target = manager.slots[fmt]
                assert torch.equal(pool.conv[source.id], pool.conv[target.id])
                if fmt == "fp32":
                    assert torch.equal(pool.recurrent[source.id], pool.recurrent[target.id])
            manager.assert_invariants()
            for i in range(prefix, prefix + steps):
                # The next observed token is held fixed even when argmax differs.
                logits = _forward(engine, [Chunk(k, [ids[i]], i) for k in keys], decode=True)
                values = logits.float()
                ref, candidates = values[:1], values[1:]
                logp = ref.log_softmax(-1)
                logq = candidates.log_softmax(-1)
                logm = torch.logaddexp(logp, logq) - 0.6931471805599453
                js = 0.5 * ((logp.exp() * (logp - logm)).sum(-1) + (logq.exp() * (logq - logm)).sum(-1))
                agree = (ref.argmax(-1) == candidates.argmax(-1)).float()
                delta = logp[:, ids[i + 1]] - logq[:, ids[i + 1]]
                metrics = (agree, js.clamp_min(0), delta, (ref - candidates).abs().amax(-1))
                observed.append(torch.stack(metrics, dim=-1))
            manager.assert_invariants()
            for key in keys:
                manager.release(key)
            torch.cuda.synchronize()
            assert not engine.cache.used_blocks and pool.free_slots == pool.capacity
        values = torch.stack(observed).cpu()
        assert torch.isfinite(values).all()
        assert engine.graph_manager.stats()["replays"] == steps * len(sequences)
        result = {"model": engine.config.model, "prefix_tokens": prefix, "steps": steps,
                  "sequences": len(sequences), "rows": len(observed)}
        for i, (fmt, store) in enumerate(stores.items()):
            agree, js, delta, difference = values[:, i].unbind(-1)
            stats = store.stats()
            assert stats["restores"] == stats["offloads"] == stats["prefetches"] == len(sequences)
            result[fmt] = {
                "top1": int(agree.sum()), "js_mean": float(js.mean()), "js_max": float(js.max()),
                "nll_delta_mean": float(delta.mean()), "max_logit_error": float(difference.max()),
                "bytes_per_slot": store.bytes_per_slot, "staging_bytes": store.staging_bytes,
                "save_ms": stats["save_ms"], "restore_ms": stats["restore_ms"],
            }
        assert result["fp32"]["max_logit_error"] == 0 and result["fp32"]["top1"] == len(observed)
        return result
    finally:
        for store in stores.values():
            store.clear()
        for key in list(engine.cache.recurrent):
            manager.release(key)
        engine.stop()


@torch.inference_mode()
def test_compressed_forks_share_private_decode_suffixes():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from weaveinfer.core.config import EngineConfig
    from weaveinfer.engine.runtime import Engine
    from weaveinfer.models.qwen.adapter import QwenAdapter

    torch.manual_seed(350)
    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, pad_token_id=0, layer_types=["linear_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.5,
                         "mrope_section": [2, 1, 1]},
    )
    adapter = QwenAdapter(Qwen3_5ForCausalLM(cfg).cuda().bfloat16(), "cuda:0", attention_backend="triton")
    adapter.tokenizer = object()
    config = EngineConfig(max_model_len=96, kv_num_blocks=32, max_num_seqs=4, hybrid_kernels=True,
                          trace_steps=False, attention_backend="triton", cuda_graph=True)
    sequences = [list(range(64)), list(reversed(range(64)))]
    report = _measure_compression(Engine(config, adapter), sequences, prefix=32, steps=20)
    assert report["rows"] == 40


@pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_COLD_QUALITY") != "1", reason="requires real Qwen3.5 weights")
@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_real_cold_quality(model):
    """English and Chinese teacher-forced continuations after one cold round trip."""
    import gc
    import json

    from weaveinfer.core.config import EngineConfig
    from weaveinfer.engine.runtime import Engine
    from weaveinfer.models.qwen.adapter import QwenAdapter
    from weaveinfer.models.revisions import MODEL_REVISIONS

    gc.collect()
    torch.cuda.empty_cache()
    revision = MODEL_REVISIONS[model]
    adapter = QwenAdapter.from_pretrained(model, revision=revision, attention_backend="triton")
    config = EngineConfig(model=model, model_revision=revision, max_model_len=768, kv_num_blocks=192,
                          max_num_seqs=4, trace_steps=False, hybrid_kernels=True,
                          attention_backend="triton", cuda_graph=True)
    english = "".join(
        f"At station {i}, {3 + i % 8} passengers boarded the northbound train. "
        f"The train then traveled {4 + i % 5} kilometers. The conductor reported a delay of {i % 6} minutes.\n"
        for i in range(24)
    )
    chinese = "".join(
        f"第{i}次观测记录，水库上游累计降雨量为{7 * i}毫米，"
        f"入库流量为每秒{120 + i % 13}立方米。工程师根据气象预报调整了闸门开度。\n"
        for i in range(24)
    )
    sequences = [adapter.tokenizer.encode(s, add_special_tokens=False) for s in (english, chinese)]
    report = _measure_compression(Engine(config, adapter), sequences, prefix=512, steps=160)
    print("COLD35", json.dumps(report, allow_nan=False), flush=True)


@torch.inference_mode()
def test_recycled_snapshot_can_be_overwritten_while_cpu_copy_is_pending(monkeypatch):
    pool = StatePool(StateLayout((0, 3), (2000, 4), (4, 80, 128)), 2, "cuda", torch.bfloat16)
    store = ColdStore(pool, 1, "fp32")
    source, stream = pool.acquire("source"), torch.cuda.Stream()
    transfer = torch.Tensor.copy_

    def check_order(dst, src, *args, **kwargs):
        if dst.device.type == "cpu" and src.is_cuda:
            # Before each D2H submission, the snapshot slot is already back
            # on the compute stream and no DMA source aliases the state pool.
            assert pool._streams[hot.id] == stream
            assert src.data_ptr() in {t.data_ptr() for t in store._encoded}
            assert torch.cuda.current_stream() == store.stream
        return transfer(dst, src, *args, **kwargs)

    with torch.cuda.stream(stream):
        pool.validate(source)
        pool.conv[source.id].fill_(7)
        pool.recurrent[source.id].fill_(11)
        hot = pool.clone(source, "checkpoint")
        with monkeypatch.context() as patch:
            patch.setattr(torch.Tensor, "copy_", check_order)
            handle = store.offload(hot)
        pool.recycle_snapshot(hot)
        pool.conv[source.id].fill_(13)
        pool.recurrent[source.id].fill_(17)
        newer = pool.clone(source, "next")
        assert newer.id == hot.id
        store.restore(handle, source)
        assert torch.all(pool.conv[source.id] == 7) and torch.all(pool.recurrent[source.id] == 11)
        assert torch.all(pool.conv[newer.id] == 13) and torch.all(pool.recurrent[newer.id] == 17)
    pool.retire(source)
    pool.retire(newer)
    store.clear()
    torch.cuda.synchronize()
    assert pool.free_slots == pool.capacity
