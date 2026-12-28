"""Dense and hybrid Qwen text decoder parity, including chunk boundaries."""
import gc
import os
from dataclasses import replace

import pytest
import torch

from weaveinfer.execution.state import BatchExecution, ExecutionState
from weaveinfer.memory.allocator import CacheLayout, PagedKVCache
from weaveinfer.models.qwen.adapter import QwenAdapter
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.scheduler.policies import Chunk


@pytest.mark.parametrize("hybrid", [False, True])
@torch.inference_mode()
def test_interleaved_qwen3(hybrid):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig, Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(42)
    args = {"vocab_size": 64, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16}
    if hybrid:
        config = Qwen3_5TextConfig(**args, layer_types=["linear_attention", "full_attention"],
                                   linear_num_key_heads=2, linear_num_value_heads=4,
                                   linear_key_head_dim=16, linear_value_head_dim=16,
                                   rope_parameters={"rope_type": "default", "rope_theta": 1e7,
                                                    "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]})
        base = Qwen3_5ForCausalLM(config)
    else:
        base = Qwen3ForCausalLM(Qwen3Config(**args))
    adapter = QwenAdapter(base, "cpu")
    cache = PagedKVCache(CacheLayout(adapter.layers, 12, 4, 2, 16), device="cpu", dtype=torch.float32)
    batch = BatchExecution(ExecutionState())
    prompts = {"a": [1, 2, 3, 4, 5, 6], "b": [9, 7, 5, 3, 2, 1]}
    for key in prompts:
        cache.reserve(key, 6)
    for start, end, order in [(0, 3, "ab"), (3, 5, "ba"), (5, 6, "ab")]:
        chunks = [Chunk(k, prompts[k][start:end], start) for k in order]
        for k, out in zip(order, adapter.forward(chunks, cache, batch)):
            expected = base(torch.tensor([prompts[k][:end]]), use_cache=False).logits[0, -1]
            torch.testing.assert_close(out, expected, atol=2e-4, rtol=2e-4)
    for key in prompts:
        cache.free_request(key)
    assert not cache.recurrent and not cache.used_blocks


@pytest.fixture
def isolated_gpu_model():
    # FastAPI and TestClient can keep the previous engine alive in cycles
    # until Python's next GC. Only one full checkpoint should reside on GPU.
    if os.getenv("WEAVEINFER_RUN_QWEN3_TESTS") != "1":
        pytest.skip("Set WEAVEINFER_RUN_QWEN3_TESTS=1 to load official Qwen3 family weights")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    yield
    gc.collect()
    torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.usefixtures("isolated_gpu_model")
@pytest.mark.parametrize("model", [name for name in MODEL_REVISIONS if name.startswith("Qwen/Qwen3")])
def test_official_qwen3(model):
    from fastapi.testclient import TestClient

    from weaveinfer.core.config import EngineConfig
    from weaveinfer.engine.runtime import Engine
    from weaveinfer.serving.api.server import create_app

    revision = MODEL_REVISIONS[model]
    adapter = QwenAdapter.from_pretrained(model, revision=revision, dtype="bfloat16", attention_backend="triton")
    assert adapter.hybrid == model.startswith("Qwen/Qwen3.5-")
    if adapter.config.tie_word_embeddings:
        assert adapter.model.lm_head.weight.data_ptr() == adapter.model.model.embed_tokens.weight.data_ptr()
    config = EngineConfig(model=model, model_revision=revision, attention_backend="triton", kv_num_blocks=128,
                          prefill_chunk_size=4, trace_steps=False, cuda_graph=not adapter.hybrid)
    engine = Engine(config, adapter)
    prompt = "The capital of France is"
    ids = adapter.tokenizer.encode(prompt, add_special_tokens=False)
    with torch.inference_mode():
        expected = adapter.model(torch.tensor([ids], device="cuda")).logits[0, -1]
        if adapter.hybrid:
            lease = engine.hybrid_state.try_reserve("ref", len(ids))
        else:
            engine.cache.reserve("ref", len(ids))
        actual = adapter.forward([Chunk("ref", ids, 0)], engine.cache, BatchExecution(engine.execution))[0]
        if adapter.hybrid:
            engine.hybrid_state.commit(lease)
            engine.hybrid_state.release("ref")
        else:
            engine.cache.free_request("ref")
        assert expected.argmax() == actual.argmax()
        similarity = torch.cosine_similarity(expected.float(), actual.float(), dim=0).item()
        assert similarity > 0.999
    if not adapter.hybrid:
        _check_prefix_pressure(config, adapter)
    initial = engine.cache.used_blocks
    # Drive FCFS manually to verify actual chunk sizes and cancellation while
    # another request is crossing a page boundary, before starting the worker.
    first = engine.submit("Give a short answer. " * 5 + prompt, max_tokens=2)
    second = engine.submit("请简短回答以下问题。" * 4, max_tokens=2)
    assert len(first.prompt_ids) > 16 and len(second.prompt_ids) > 4
    assert engine.step() and not engine.fault
    assert first.cached_tokens == second.cached_tokens == 4
    assert engine.cancel(second.request_id)
    assert second.request_id not in engine.cache.recurrent
    for target in (8, 12, 16):
        assert engine.step() and not engine.fault
        assert first.cached_tokens == target
    assert engine.step() and first.cached_tokens > 16
    assert engine.cancel(first.request_id)
    assert engine.cache.used_blocks == initial and not engine.cache.recurrent
    with TestClient(create_app(config, engine)) as client:
        response = client.post("/v1/completions", json={"model": model, "prompt": prompt, "max_tokens": 8})
        assert response.status_code == 200, response.text
        text = response.json()["choices"][0]["text"]
        print(model, "logits_cosine", similarity, "output", repr(text),
              "peak_allocated_mib", round(torch.cuda.max_memory_allocated() / 2**20))
        assert text.strip().startswith("Paris")
        if not adapter.hybrid:
            assert engine.graph_manager.stats()["replays"] > 0
        assert engine.cache.used_blocks == initial and not engine.cache.recurrent


def _check_prefix_pressure(config, adapter):
    from weaveinfer.core.request import State
    from weaveinfer.engine.runtime import Engine

    limited = replace(config, prefix_cache=True, cuda_graph=False, max_model_len=16,
                      kv_num_blocks=4, kv_block_size=4, prefill_chunk_size=16)
    engine = Engine(limited, adapter)
    try:
        for unit, count in ((" A", 8), (" B", 8), (" C", 4)):
            if count == 4:
                assert engine.cache.free_blocks == 0
            req = engine.submit(unit * count, max_tokens=1)
            assert len(req.prompt_ids) == count
            assert engine.step() and req.state is State.FINISHED
            engine.cache.assert_invariants()
        assert engine.prefix_cache.evictions == 1
        assert engine.cache.free_blocks == 1
    finally:
        engine.stop()
        engine.prefix_cache.evict(4)
    assert not engine.cache.used_blocks
