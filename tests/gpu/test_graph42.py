"""Numerical controls for BF16 hybrid CUDA Graph decode."""
import pytest
import torch

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
@torch.inference_mode()
def test_graph_norm_matches_qwen_offset_and_rotary_rounding(batch):
    pytest.importorskip("triton")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm

    from flexengine.inference.kernels.qwen_graph import decode_norm
    from flexengine.inference.models.qwen2 import QwenAdapter

    torch.manual_seed(4052 + batch)
    for width in (2560, 4096):
        layer = Qwen3_5RMSNorm(width).bfloat16().cuda()
        layer.weight.normal_(std=0.2)
        hidden = torch.randn((batch, width), dtype=torch.bfloat16, device="cuda")
        torch.testing.assert_close(decode_norm(hidden, layer), layer(hidden), atol=0, rtol=0)
    # Query rows are separated by attention gate data. Keys are contiguous.
    adapter = object.__new__(QwenAdapter)
    adapter.dim, adapter.rotary_dim = 256, 64
    adapter.inv_freq = torch.rand(32, device="cuda")
    pos = torch.randint(0, 2048, (batch,), device="cuda")
    q = torch.randn(batch, 16, 512, device="cuda", dtype=torch.bfloat16)[..., :256]
    k = torch.randn(batch, 4, 256, device="cuda", dtype=torch.bfloat16)
    layer = Qwen3_5RMSNorm(256).bfloat16().cuda()
    layer.weight.normal_(std=0.2)
    rope = adapter._rope_factors(pos, q.dtype)
    expected = adapter._rope(layer(q), layer(k), pos)
    for x, ref in zip((q, k), expected, strict=True):
        torch.testing.assert_close(decode_norm(x, layer, rope), ref, atol=0, rtol=0)


@pytest.mark.parametrize("length", [64, 128])
@torch.inference_mode()
def test_native_chunk_graph_replay_overwrites_history(length):
    from flexengine.engine.execution.chunk_graph import ChunkGraph, native_chunk
    from flexengine.engine.kv_cache.state_pool import StateLayout, StatePool

    torch.manual_seed(4200 + length)
    pool = StatePool(StateLayout((0,), (128, 4), (4, 16, 16)), 2, "cuda", torch.bfloat16)
    pool.recurrent.fill_(float("nan"))
    graph = ChunkGraph(pool, length)
    for cached in (True, False, True):
        q, k, v = torch.randn(3, 1, length, 4, 16, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(1, length, 4, device="cuda")
        beta = torch.rand(1, length, 4, device="cuda", dtype=q.dtype)
        previous = torch.randn(1, 4, 16, 16, device="cuda") if cached else None
        args = (q, k, v, g, beta, previous)
        expected = native_chunk(*args)
        actual = graph.run(*args)
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert graph.replays == 3
    assert pool.recurrent.isnan().all()
