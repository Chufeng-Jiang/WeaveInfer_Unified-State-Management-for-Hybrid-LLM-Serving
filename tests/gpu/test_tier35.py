"""End-to-end FCFS prefix reuse through the GPU and CPU tiers on real Qwen weights."""
import gc
import json
import os
from dataclasses import replace

import pytest
import torch

from flexengine.engine.config import EngineConfig
from flexengine.engine.runtime import Engine
from flexengine.inference.models.qwen2 import QwenAdapter
from flexengine.inference.models.revisions import MODEL_REVISIONS

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
    pytest.mark.skipif(os.getenv("FLEX_RUN_COLD_QUALITY") != "1", reason="real cold quality checks disabled"),
]


def _workload(tokenizer):
    """One aligned checkpoint per route. Only the question changes on reuse."""
    first, second, prefixes = [], [], set()
    for route in ("North", "East", "West", "South"):
        base = f"{route} station timetable. "
        base += "The next train departs every five minutes and stops at the city center. " * 5
        a = base + "Continue this sequence of even numbers: 2, 4, 6,"
        b = base + "Continue this sequence of odd numbers: 1, 3, 5,"
        left, right = [tokenizer.encode(p, add_special_tokens=False) for p in (a, b)]
        assert 65 < len(left) < 128 and 65 < len(right) < 128
        assert left[:64] == right[:64] and left[64:] != right[64:]
        prefixes.add(tuple(left[:64]))
        first.append(a)
        second.append(b)
    assert len(prefixes) == 4
    # D is still hot. Its admission should prefetch A and B from the queue.
    return first, [second[-1], *second[:-1]]


def _run(adapter, config, phases):
    engine = Engine(config, adapter)
    manager = engine.hybrid_state
    outputs, reused = [], []
    staged_while_queued = 0
    try:
        for phase, prompts in enumerate(phases):
            requests = [engine.submit(p, max_tokens=8, temperature=0, seed=35) for p in prompts]
            for step in range(100):
                if not engine.all_requests:
                    break
                engine.step()
                assert engine.fault is None, engine.fault
                manager.assert_invariants()
                if config.prefix_cache and phase == 1 and step == 0:
                    assert list(engine.waiting) == requests[1:]
                    staged_while_queued = engine.checkpoints.cold.stats()["staged"]
                    assert staged_while_queued == 2
            assert not engine.all_requests and not engine.waiting and not engine.running
            for req in requests:
                assert not req.error and req.finish_reason in ("stop", "length") and req.generated_ids
                outputs.append((req.generated_ids, req.finish_reason))
                reused.append(req.saved_prefill_tokens)
                assert req.prefix_cache_hit == (req.saved_prefill_tokens > 0)
            # Separate priming from the queued fork wave. No barriers inside
            # the second wave, including between prediction and admission.
            torch.cuda.synchronize()
        snap = engine.snapshot()
        assert snap["requests_total"] == snap["requests_completed"] == 8
        assert not snap["requests_cancelled"]
        assert snap["cuda_graph"]["replays"] == sum(len(tokens) - 1 for tokens, _ in outputs) > 0
        assert snap["hybrid_state"]["active"] == snap["hybrid_state"]["leases"] == 0
        assert snap["hybrid_state"]["aborts"] == snap["hybrid_state"]["duplicate_releases"] == 0
        if config.prefix_cache:
            assert reused == [0] * 4 + [64] * 4
            cp = snap["checkpoints"]
            assert cp["entries"] == cp["insertions"] == cp["hits"] == 4
            assert cp["evictions"] == 0 and cp["hot_entries"] == 1
            assert cp["cold_hits"] == 3 and cp["saved_tokens"] == 256
            cold = cp["cold"]
            assert cold["entries"] == cold["restores"] == cold["offloads"] == cold["prefetches"] == 3
            assert cold["prefetch_hits"] + cold["prefetch_waits"] == 3
            assert cold["staged"] == cold["cancelled_prefetches"] == 0
            assert cold["d2h_bytes"] == cold["h2d_bytes"] == cold["bytes_per_slot"] * 3
            assert snap["cache_used_blocks"] == snap["prefix_shared_blocks"] == 16
        else:
            assert reused == [0] * 8 and not snap["cache_used_blocks"]
    finally:
        engine.stop()
        torch.cuda.synchronize()
    manager.assert_invariants()
    assert not engine.cache.used_blocks and not manager.pending
    assert manager.pool.free_slots == manager.pool.capacity
    if engine.checkpoints:
        stats = engine.checkpoints.stats()
        assert not stats["entries"] and not engine.checkpoints.predictions
        assert stats["cold"]["free"] == 3 and stats["cold"]["staged"] == 0
    return outputs, snap, staged_while_queued


@torch.inference_mode()
def _compare(model, adapter):
    phases = _workload(adapter.tokenizer)
    cfg = EngineConfig(
        model=model, model_revision=MODEL_REVISIONS[model], scheduler_policy="fcfs",
        prefix_cache=True, hybrid_kernels=True, cuda_graph=True, attention_backend="triton",
        checkpoint_policy="fixed", checkpoint_interval=64, checkpoint_slots=1,
        cold_slots=3, cold_dtype="fp32", cold_prefetch=True, hybrid_state_slots=1,
        max_num_seqs=1, max_model_len=160, max_num_batched_tokens=64, prefill_chunk_size=64,
        kv_block_size=16, kv_num_blocks=32, trace_steps=False,
    )
    plain, baseline, _ = _run(adapter, replace(cfg, prefix_cache=False, cold_slots=0), phases)
    tiered, snap, staged = _run(adapter, cfg, phases)
    assert tiered == plain
    assert snap["steps"] + 4 == baseline["steps"]
    cp = snap["checkpoints"]
    cold = cp["cold"]
    report = {
        "model": model, "requests": len(tiered), "matched": sum(x == y for x, y in zip(tiered, plain, strict=True)),
        "output_tokens": sum(len(ids) for ids, _ in tiered),
        "baseline_steps": baseline["steps"], "steps": snap["steps"], "graph_replays": snap["cuda_graph"]["replays"],
        "hits": cp["hits"], "cold_hits": cp["cold_hits"], "saved_tokens": cp["saved_tokens"],
        "staged_while_queued": staged, "cleanup_ok": True,
        **{k: cold[k] for k in ("offloads", "restores", "prefetches", "prefetch_hits", "prefetch_waits",
                                "d2h_bytes", "h2d_bytes", "bytes_per_slot", "staging_bytes")},
    }
    print("TIER35", json.dumps(report, allow_nan=False), flush=True)


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
def test_real_tiered_reuse(model):
    gc.collect()
    torch.cuda.empty_cache()
    adapter = QwenAdapter.from_pretrained(model, revision=MODEL_REVISIONS[model], dtype="bfloat16",
                                          attention_backend="triton")
    _compare(model, adapter)
