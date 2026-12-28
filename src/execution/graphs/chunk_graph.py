"""Reusable single-sequence chunk solver for BF16 grouped prefill."""

from __future__ import annotations

import torch


def native_chunk(q, k, v, g, beta, previous):
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    return torch_chunk_gated_delta_rule(
        q,
        k,
        v,
        g=g,
        beta=beta,
        initial_state=previous,
        output_final_state=True,
        use_qk_l2norm_in_kernel=True,
    )


class ChunkGraph:
    """Preserve native B=1 triangular solves, with fixed addresses per engine.

    Capture during engine setup using scratch inputs only. No layer weights,
    request pages or private recurrent views are captured. The serialized
    engine copies each result before submitting the next replay.
    """

    @torch.inference_mode()
    def __init__(self, pool, length):
        device = pool.device
        heads, key, value = pool.layout.recurrent_shape
        shape = (1, length, heads)
        q = torch.zeros((*shape, key), device=device, dtype=pool.conv.dtype)
        k = torch.zeros_like(q)
        v = torch.zeros((*shape, value), device=device, dtype=q.dtype)
        g = torch.zeros(shape, device=device, dtype=torch.float32)
        beta = torch.zeros(shape, device=device, dtype=q.dtype)
        state = torch.zeros((1, heads, key, value), device=device, dtype=pool.recurrent.dtype)
        self.inputs = q, k, v, g, beta, state
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            native_chunk(*self.inputs)
        stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.outputs = native_chunk(*self.inputs)
        self.replays = 0

    def run(self, q, k, v, g, beta, previous):
        for dst, src in zip(self.inputs, (q, k, v, g, beta, previous), strict=True):
            if src is None:
                dst.zero_()
            else:
                dst.copy_(src)
        self.graph.replay()
        self.replays += 1
        return self.outputs
