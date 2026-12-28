"""Opt in with FLEX_RUN_SCHEDULER_TESTS=1 for real Qwen3.5 scheduling parity."""
import gc
import json
import math
import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from flexengine.engine.config import EngineConfig
from flexengine.engine.runtime import Engine
from flexengine.engine.scheduler.state import State
from flexengine.inference.models.registry import load_adapter
from flexengine.inference.models.revisions import MODEL_REVISIONS

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.getenv("FLEX_RUN_SCHEDULER_TESTS") != "1", reason="real scheduler tests disabled"),
]

PROMPTS = ("The capital of France is", "The capital of Italy is", "The capital of Japan is")


def _run_batch(config, adapter, prompt_ids, reference=None):
    engine = Engine(config, adapter)
    # Keep all three rows active for one prefill and three decode steps, even
    # if the model emits EOS. Sampling remains greedy in both runs.
    engine.eos_ids.clear()
    try:
        initial = engine.cost.stats()
        assert initial["version"] == 2 and initial["observations"] == 0
        if reference is None:
            assert initial["offline_samples"] == initial["offline_warmup"] == 0
        else:
            assert initial["offline_samples"] == initial["offline_warmup"] == 2
            calibrated = engine.cost.estimate(0, len(PROMPTS), sum(map(len, prompt_ids)), len(PROMPTS))
            assert calibrated == pytest.approx(reference)
            assert 0 < calibrated.confidence <= 1

        requests = [engine.submit(prompt, max_tokens=4, temperature=0.0) for prompt in PROMPTS]
        assert [req.prompt_ids for req in requests] == prompt_ids
        for step in range(4):
            assert engine.step(), engine.fault
            assert all(len(req.generated_ids) == step + 1 for req in requests)
            engine.hybrid_state.assert_invariants()
            assert not engine.hybrid_state.pending
        assert all(req.state == State.FINISHED for req in requests)
        torch.cuda.synchronize()
        engine.hybrid_state.pool.reap()
        state = engine.hybrid_state.stats()
        assert state["peak_active"] == state["free"] == state["capacity"] == len(PROMPTS)
        assert state["leases"] == state["pending"] == state["active"] == state["aborts"] == 0
        assert not engine.cache.used_blocks and not engine.cache.recurrent

        records = [json.loads(line) for line in (Path(config.trace_dir) / "steps.jsonl").read_text().splitlines()]
        assert len(records) == 4
        assert [row["decode_tokens"] for row in records] == [0, 3, 3, 3]
        assert [row["cost_model"]["last_warmup"] for row in records] == [True, True, False, False]
        for row in records:
            assert row["batch_size"] == 3 and row["policy"] == config.scheduler_policy
            assert row["cost_model"]["version"] == 2 and row["gpu_ms"] > 0
            assert 0 < row["predicted_p50_ms"] <= row["predicted_ms"] < math.inf
        if reference is not None:
            # The first decode has no online decode data. Its forecast must
            # come from the previous engine's steady-state measurements.
            first = records[1]
            assert first["predicted_p50_ms"] == pytest.approx(reference.p50_ms)
            assert first["predicted_ms"] == pytest.approx(reference.p95_ms)
            assert first["prediction_confidence"] == pytest.approx(reference.confidence)
            assert records[-1]["scheduler"]["switches"] >= 1
            assert records[-1]["scheduler"]["policy_steps"]["decode_first"] > 0

        estimate = engine.cost.estimate(0, len(PROMPTS), sum(map(len, prompt_ids)), len(PROMPTS))
        tokens = [req.generated_ids for req in requests]
        print(config.model, config.scheduler_policy, "tokens", tokens, "policies",
              [row["scheduler"]["policy"] for row in records], "offline", initial["offline_samples"],
              "offline_warmup", initial["offline_warmup"], "decode_estimate", estimate, flush=True)
        return tokens, estimate
    finally:
        engine.stop()


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_scheduler_offline_profile_and_greedy_parity(model, tmp_path):
    gc.collect()
    torch.cuda.empty_cache()
    revision = MODEL_REVISIONS[model]
    adapter = load_adapter(model, device="cuda:0", dtype="bfloat16", revision=revision,
                           attention_backend="triton", rmsnorm_backend="torch")
    prompt_ids = [adapter.tokenizer.encode(p, add_special_tokens=False) for p in PROMPTS]
    # A short observation window lets auto see sustained decode pressure
    # during this four-step run without extending the generation budget.
    config = EngineConfig(model=model, model_revision=revision, device="cuda:0", dtype="bfloat16",
                          scheduler_policy="state_aware", hybrid_state_backend="pool", attention_backend="triton",
                          max_num_seqs=3, kv_num_blocks=12, kv_block_size=16, max_model_len=64,
                          max_num_batched_tokens=48, prefill_chunk_size=16, policy_window=2, policy_min_dwell=2,
                          itl_slo_ms=1000, trace_steps=True, trace_dir=str(tmp_path / "state_aware"))
    try:
        expected, reference = _run_batch(config, adapter, prompt_ids)
        auto = replace(config, scheduler_policy="auto", cost_profile=config.trace_dir,
                       trace_dir=str(tmp_path / "auto"))
        actual, _ = _run_batch(auto, adapter, prompt_ids, reference)
        assert actual == expected
    finally:
        del adapter
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
