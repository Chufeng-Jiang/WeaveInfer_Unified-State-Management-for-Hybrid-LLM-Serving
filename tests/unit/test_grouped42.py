"""Checks for reference prefill over grouped, non-contiguous cache slots."""
from dataclasses import replace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.execution.capabilities import ExecutionCapabilities
from weaveinfer.execution.state import BatchExecution
from weaveinfer.scheduler.cost_model.model import _execution_path
from weaveinfer.serving.cli.server import apply_args, build_parser


def test_packed_arithmetic_configuration(monkeypatch):
    monkeypatch.delenv("WEAVEINFER_PACKED_NUMERICS", raising=False)
    monkeypatch.setenv("WEAVEINFER_PACKED_PREFILL", "true")
    auto = EngineConfig.from_env()
    assert auto.packed_numerics == "auto"
    for mode in ("fast", "grouped"):
        apply_args(build_parser().parse_args(["--packed-numerics", mode]))
        cfg = EngineConfig.from_env()
        assert cfg.packed_numerics == mode
        assert _execution_path(cfg) != _execution_path(auto)
        assert _execution_path(replace(cfg, packed_prefill=False)) == _execution_path(
            replace(auto, packed_prefill=False))
    with pytest.raises(ValueError, match="packed_numerics"):
        EngineConfig(packed_numerics="typo")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=[
    pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")])])
@torch.inference_mode()
def test_grouped_history_and_attention_match_native(device):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    from weaveinfer.engine.runtime import Engine
    from weaveinfer.models.linear_state import (
        gather_linear_states,
        pack_rows,
        paged_attention,
        run_delta,
    )
    from weaveinfer.models.qwen.adapter import QwenAdapter
    from weaveinfer.scheduler.policies import Chunk

    torch.manual_seed(420)
    config = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"], pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.5,
                         "mrope_section": [2, 1, 1]},
    )
    adapter = QwenAdapter(Qwen3_5ForCausalLM(config).to(device).bfloat16(), device, attention_backend="triton")
    adapter.tokenizer = object()
    cfg = EngineConfig(device=device, max_model_len=64, kv_num_blocks=32, max_num_seqs=8,
                       attention_backend="triton", hybrid_kernels=True, trace_steps=False, packed_numerics="grouped")
    reference, candidate = (Engine(replace(cfg, packed_prefill=packed), adapter) for packed in (False, True))
    try:
        for engine in (reference, candidate):
            pool = engine.cache.state_pool
            pool.conv.fill_(float("nan"))
            pool.recurrent.fill_(float("nan"))
        for chunks in ([Chunk(str(i), [1, 2, i], 0) for i in range(4)],
                       [Chunk("3", [1] * 16, 3), Chunk("1", [4] * 16, 3), Chunk("4", [7, 8], 0),
                        Chunk("0", [0] * 7, 3)]):
            outputs = []
            for engine in (reference, candidate):
                cache = engine.cache
                leases = [engine.hybrid_state.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
                if device == "cuda":
                    outputs.append(torch.stack(adapter.forward(chunks, cache, BatchExecution(engine.execution))))
                else:
                    # Run just the variable-length mixer and masked attention on CPU.
                    from weaveinfer.models.qwen.grouped import GroupedPrefill
                    states = gather_linear_states(config, chunks, cache)
                    ids = torch.tensor([v for c in chunks for v in c.input_ids])
                    pos = torch.tensor([i for c in chunks for i in range(c.start, c.start + len(c.input_ids))])
                    h = adapter.model.model.embed_tokens(ids)
                    linear, full = adapter.model.model.layers
                    q, k, v, gate = adapter._project(full.self_attn, h, pos)
                    if engine is reference:
                        mixed = run_delta(linear, h, [len(c.input_ids) for c in chunks], states)
                        att = paged_attention(q, k, v, chunks, cache, 0, pos, "materialized")
                        att = att * gate.reshape_as(att).sigmoid()
                    else:
                        rows, _, tables, active, _ = pack_rows(chunks, states, cache)
                        plan = GroupedPrefill(chunks, cache, rows, tables, pos, active, engine.execution.chunk_graphs)
                        mixed = plan.mixer(linear.linear_attn, h, 0)
                        for c, part_k, part_v, state in zip(chunks, k.split([len(c.input_ids) for c in chunks]),
                                                            v.split([len(c.input_ids) for c in chunks]), states, strict=True):
                            cache.write(0, c.request_id, c.start, part_k, part_v)
                            state.mark_initialized()
                        att = plan.attention(q, gate, cache, 0).flatten(1)
                    outputs.append(torch.cat((mixed, att), dim=1))
                for lease in leases:
                    engine.hybrid_state.commit(lease)
                engine.hybrid_state.assert_invariants()
            assert torch.isfinite(outputs[1]).all()
            torch.testing.assert_close(*outputs, atol=0.002, rtol=0.01)
            for name in ("conv", "recurrent"):
                a, b = [getattr(e.cache.state_pool, name) for e in (reference, candidate)]
                torch.testing.assert_close(a, b, equal_nan=True, atol=1e-5, rtol=1e-5)
        assert candidate.execution.grouped_prefill_steps == (2 if device == "cuda" else 0)
    finally:
        for engine in (reference, candidate):
            for key in list(engine.cache.recurrent):
                engine.hybrid_state.release(key)
            engine.stop()


def test_group_admission_shares_margin_only_for_matching_length():
    from types import SimpleNamespace

    from weaveinfer.scheduler.state_aware import StateAwareScheduler

    cost = SimpleNamespace(
        family="qwen3_5_text", weights=8 * 2**30,
        estimate=lambda *_: SimpleNamespace(confidence=0., p95_ms=90.),
    )
    features = ExecutionCapabilities(packed_prefill=True, grouped_prefill=True)
    scheduler = StateAwareScheduler(EngineConfig(), cost, SimpleNamespace(), None, capabilities=features)
    assert scheduler._fit(64, 128, 12, 512, 15, 150, False, 64) == 64
    assert scheduler._fit(64, 128, 12, 512, 15, 150, False, 48) == 0
    assert scheduler._fit(64, 128, 12, 512, 15, 80, False, 64) == 0
