"""Tiny device-only checks against Transformers, without downloading weights."""
from types import SimpleNamespace

import pytest
import torch

from flexengine.engine.kv_cache.state_pool import StateLayout, StatePool
from flexengine.inference.models.linear_state import LinearState, run_delta_decode

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@pytest.mark.parametrize("graph", [False, True])
@torch.inference_mode()
def test_pool_decode_matches_transformers_after_slot_remapping(graph):
    pytest.importorskip("triton")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    from flexengine.inference.kernels.hybrid_qwen import delta_decode

    torch.manual_seed(331)
    config = SimpleNamespace(
        hidden_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
        hidden_act="silu", rms_norm_eps=1e-6, layer_types=["linear_attention", "full_attention", "linear_attention"],
    )
    mixer = Qwen3_5GatedDeltaNet(config, 2).cuda().bfloat16().eval()
    layer = SimpleNamespace(linear_attn=mixer)
    reference = StatePool(StateLayout.from_config(config), 6, "cuda", torch.bfloat16)
    reference.conv.normal_()
    reference.recurrent.normal_(std=0.05)
    states = [LinearState(reference, reference.acquire(str(i)), initialized=True) for i in range(6)]
    conv, recurrent = reference.conv.clone(), reference.recurrent.clone()
    x = torch.zeros(4, config.hidden_size, device="cuda", dtype=torch.bfloat16)
    slots = torch.zeros(4, device="cuda", dtype=torch.long)
    active = torch.zeros(4, device="cuda", dtype=torch.bool)

    def run():
        return delta_decode(mixer, x, conv, recurrent, slots, 1, active)

    if graph:
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            run()
        torch.cuda.current_stream().wait_stream(warm)
        capture = torch.cuda.CUDAGraph()
        with torch.cuda.graph(capture):
            out = run()

    for order in ([5, 2, 0], [4, 5, 2, 1], [2], [1, 0, 5]):
        n = len(order)
        active.zero_()
        active[:n] = True
        # An inactive graph row aliases a live slot or carries an invalid sentinel.
        slots.fill_(order[0] if n == 3 else -1)
        slots[:n] = torch.tensor(order, device="cuda")
        x.normal_()
        before_conv, before_rec = conv.clone(), recurrent.clone()
        if graph:
            capture.replay()
        else:
            out = run()
        expected = run_delta_decode(layer, x[:n], [states[i] for i in order])
        assert torch.count_nonzero(out[n:]) == 0
        torch.testing.assert_close(out[:n], expected, atol=0.008, rtol=0.02)
        torch.testing.assert_close(conv, reference.conv, atol=0.01, rtol=0.01)
        torch.testing.assert_close(recurrent, reference.recurrent, atol=0.002, rtol=0.01)
        before_conv[order, 1] = conv[order, 1]
        before_rec[order, 1] = recurrent[order, 1]
        assert torch.equal(before_conv, conv)
        assert torch.equal(before_rec, recurrent)


@torch.inference_mode()
def test_strided_slot_convolution_with_bias_and_tail():
    pytest.importorskip("triton")
    from flexengine.inference.kernels.hybrid_qwen import slot_conv1d

    torch.manual_seed(135)
    channels = 167
    x = torch.randn(3, 256, device="cuda")[:, 42:42 + channels]
    w = torch.randn(channels, 4, device="cuda")
    bias = torch.randn(channels, device="cuda")
    pool = torch.randn(6, 2, channels, 4, device="cuda")
    expected = pool.clone()
    slots = torch.tensor([[3, 1], [8, 2], [0, 0]], device="cuda", dtype=torch.int32)[:, 0]
    active = torch.tensor([True, False, True], device="cuda")
    ids = slots[active]
    conv = torch.cat([expected[ids, 1, :, 1:], x[active].unsqueeze(-1)], -1)
    expected[ids, 1] = conv
    result = slot_conv1d(x, w, pool, slots, 1, active, bias)
    torch.testing.assert_close(result[active], torch.nn.functional.silu((conv * w).sum(-1) + bias))
    assert torch.count_nonzero(result[1]) == 0
    assert torch.equal(pool, expected)
