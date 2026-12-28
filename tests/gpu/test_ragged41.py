"""Ragged prefill must isolate fresh, cached, short and stale slot data."""
from types import SimpleNamespace

import pytest
import torch

from flexengine.engine.kv_cache.state_pool import StateLayout, StatePool
from flexengine.inference.models.linear_state import LinearState, run_delta

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


@torch.inference_mode()
@pytest.mark.parametrize("dim", [16, 128])
def test_ragged_delta_matches_native_with_poisoned_fresh_history(dim):
    pytest.importorskip("triton")
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet

    from flexengine.inference.kernels.packed_qwen import delta_chunks

    torch.manual_seed(41)
    cfg = SimpleNamespace(hidden_size=128, linear_num_value_heads=4, linear_num_key_heads=2,
                          linear_key_head_dim=dim, linear_value_head_dim=dim, linear_conv_kernel_dim=4,
                          hidden_act="silu", rms_norm_eps=1e-6, layer_types=["linear_attention", "full_attention"])
    mixer = Qwen3_5GatedDeltaNet(cfg, 0).cuda().bfloat16().eval()
    reference, packed = [StatePool(StateLayout.from_config(cfg), 8, "cuda", torch.bfloat16) for _ in range(2)]
    reference.conv.normal_()
    reference.recurrent.normal_(std=0.02)
    states = []
    fresh = {1, 4, 6}
    for i in range(8):
        slot = reference.acquire(str(i))
        if i in fresh:
            reference.conv[i].fill_(float("nan"))
            reference.recurrent[i].fill_(float("nan"))
        states.append(LinearState(reference, slot, initialized=i not in fresh))
    packed.conv.copy_(reference.conv)
    packed.recurrent.copy_(reference.recurrent)
    for order, lengths in (([2, 6, 3, 4, 1, 0], [1, 2, 3, 1, 65, 7]), ([1, 2, 0, 4, 3, 6], [2, 9, 1, 3, 8, 17])):
        rows, tokens = [], []
        for slot, size in zip(order, lengths, strict=True):
            start = len(tokens)
            prev = int(states[slot].has_previous_state())
            rows.append([start, size, slot, prev])
            tokens.extend([[start, slot, prev]] * size)
        x = torch.randn(sum(lengths), cfg.hidden_size, dtype=torch.bfloat16, device="cuda")
        expected = run_delta(SimpleNamespace(linear_attn=mixer), x, lengths, [states[i] for i in order])
        actual = delta_chunks(mixer, x, packed, 0, torch.tensor(rows, device="cuda"),
                              torch.tensor(tokens, device="cuda"))
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, atol=0.014, rtol=0.03)
        torch.testing.assert_close(packed.conv, reference.conv, atol=0.01, rtol=0.01)
        torch.testing.assert_close(packed.recurrent, reference.recurrent, atol=0.006, rtol=0.02)
        for i in (5, 7):
            assert torch.equal(packed.conv[i], reference.conv[i])
            assert torch.equal(packed.recurrent[i], reference.recurrent[i])
