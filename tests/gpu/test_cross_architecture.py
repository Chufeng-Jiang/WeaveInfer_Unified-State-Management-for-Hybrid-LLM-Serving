"""Run with WEAVEINFER_RUN_CROSS_ARCH_TESTS=1 and pytest -s for per-model diagnostics."""
import gc
import os
from dataclasses import replace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.core.request import TERMINAL, State
from weaveinfer.engine.runtime import Engine
from weaveinfer.execution.state import BatchExecution
from weaveinfer.models.registry import load_adapter
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.scheduler.policies import Chunk

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_CROSS_ARCH_TESTS") != "1", reason="real hybrid weights disabled"),
]


@pytest.fixture
def clean_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    yield
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()


def _check_logits(engine):
    adapter = engine.adapter
    ids = adapter.tokenizer.encode("The capital of France is", add_special_tokens=False)
    tokens = torch.tensor([ids], device=adapter.device)
    reference = adapter.model(tokens, use_cache=False).logits[0, -1].float()
    manager = engine.hybrid_state
    lease = manager.try_reserve("ref", len(ids))
    assert lease is not None
    try:
        actual = adapter.forward([Chunk("ref", ids, 0)], engine.cache, BatchExecution(engine.execution))[0].float()
        manager.commit(lease)
        assert reference.shape == actual.shape and actual.ndim == 1
        similarity = torch.nn.functional.cosine_similarity(reference, actual, dim=0).item()
        expected, got = reference.argmax().item(), actual.argmax().item()
        print(engine.config.model, "cosine", similarity, "hf_top1", expected, "pool_top1", got,
              "max_abs_error", (actual - reference).abs().max().item(), flush=True)
        assert similarity > 0.999
        assert expected == got
    finally:
        manager.release("ref")
        torch.cuda.synchronize()
        engine.cache.state_pool.reap()


def _generate(engine, prompt):
    request = engine.submit(prompt, max_tokens=4, temperature=0.0)
    for _ in range(32):
        if request.state in TERMINAL:
            break
        assert engine.step(), engine.fault
    assert request.state == State.FINISHED, request.error
    assert request.generated_ids
    torch.cuda.synchronize()
    engine.cache.state_pool.reap()
    return request


def _check_checkpoint_fork(engine):
    prefix = ("This is a simple exercise in world geography. Answer the following question "
              "with only one city name. The capital of ")
    first = _generate(engine, prefix + "France is")
    assert not first.prefix_cache_hit and not first.saved_prefill_tokens
    assert engine.checkpoints.hits == 0 and engine.checkpoints.insertions > 0
    branch = _generate(engine, prefix + "Italy is")
    assert first.prompt_ids[:16] == branch.prompt_ids[:16]
    assert first.prompt_ids[16:] != branch.prompt_ids[16:]
    assert engine.checkpoints.hits == 1
    assert branch.prefix_cache_hit and branch.saved_prefill_tokens == 16

    # Forget both the retained KV pages and their paired linear snapshots.
    engine.checkpoints.clear()
    torch.cuda.synchronize()
    engine.cache.state_pool.reap()
    cold = _generate(engine, prefix + "Italy is")
    print(engine.config.model, "hits", engine.checkpoints.hits, "saved_tokens", branch.saved_prefill_tokens,
          "first", first.generated_ids, "fork", branch.generated_ids, "cold", cold.generated_ids,
          "peak_mib", round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
    assert not cold.prefix_cache_hit and cold.saved_prefill_tokens == 0
    assert engine.checkpoints.hits == 1
    assert branch.generated_ids == cold.generated_ids


def _check_pressure(config, adapter):
    # Cold KV tables take two pages per request. Both fit until the first
    # decode crosses a page boundary. Compare against the same batch with
    # enough free pages, keeping tokenization, chunking and weights fixed.
    sequences = []
    for blocks in (6, 4):
        runtime = Engine(replace(config, max_model_len=48, kv_num_blocks=blocks,
                                 max_num_batched_tokens=32, prefix_cache=False), adapter)
        assert runtime.cost.offline_samples > 0 and runtime.cost.observations == 0
        runtime.eos_ids.clear()  # force the boundary even if a model predicts EOS
        try:
            batch = [runtime.submit("The capital of " + city + " is", max_tokens=4)
                     for city in ("France", "Italy")]
            for req in batch:
                # Exactly two pages irrespective of the model tokenizer.
                req.prompt_ids = (req.prompt_ids * 32)[-32:]
            for _ in range(32):
                if not runtime.all_requests:
                    break
                runtime.step()
                assert not runtime.fault
                runtime.hybrid_state.assert_invariants()
            assert all(r.state == State.FINISHED and len(r.generated_ids) == 4 for r in batch)
            assert all(len(r.token_times) == 4 for r in batch)
            assert sum(r.preemptions for r in batch) == (1 if blocks == 4 else 0)
            sequences.append([r.generated_ids for r in batch])
        finally:
            runtime.stop()
            torch.cuda.synchronize()
            assert runtime.hybrid_state.pool.free_slots == 2
            assert not runtime.cache.used_blocks
    print(config.model, "kv_pressure", sequences[1], "baseline", sequences[0], flush=True)
    assert sequences[0] == sequences[1]


@pytest.mark.parametrize("model", [
    "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B",
    "allenai/Olmo-Hybrid-7B", "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
])
@torch.inference_mode()
def test_real_hybrid_architecture(model, clean_cuda, tmp_path):
    revision = MODEL_REVISIONS[model]
    adapter = load_adapter(model, device="cuda:0", dtype="bfloat16", revision=revision,
                           attention_backend="triton", rmsnorm_backend="torch")
    config = EngineConfig(model=model, model_revision=revision, attention_backend="triton",
                          max_num_seqs=2, max_model_len=128, max_num_batched_tokens=16,
                          kv_num_blocks=16, kv_block_size=16, prefill_chunk_size=16, trace_steps=True, trace_dir=str(tmp_path),
                          prefix_cache=True, checkpoint_interval=16, checkpoint_slots=2,
                          checkpoint_policy="fixed", hybrid_state_backend="pool", scheduler_policy="state_aware")
    engine = Engine(config, adapter)
    try:
        _check_logits(engine)
        _check_checkpoint_fork(engine)
    finally:
        engine.stop()
        torch.cuda.synchronize()
        engine.cache.state_pool.reap()
    assert not engine.cache.recurrent and not engine.cache.used_blocks
    assert engine.cache.state_pool.free_slots == engine.cache.state_pool.capacity
    engine.hybrid_state.assert_invariants()
    # Reuse the recorded profile with a different page budget. The identity,
    # precision, page size and linear layout must still match.
    _check_pressure(replace(config, trace_dir="", cost_profile=str(tmp_path)), adapter)
