"""Qwen3.5 reference arithmetic with batching across equal-shaped prefill rows.

Only the time-dependent operations are grouped. Residual, MLP, full-attention
projections and the selective LM head still run on the original flat tokens.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby

import torch
import torch.nn.functional as F


@dataclass
class _Group:
    span: slice
    slots: torch.Tensor
    length: int
    start: int
    pages: torch.Tensor
    offsets: torch.Tensor
    mask: torch.Tensor


def _project_rows(projection, rows):
    """Keep the M dimension of each BF16 GEMM identical to native prefill.

    Flattening [requests, length, hidden] can change the chosen GEMM and
    round differently even before the first recurrent update.
    """
    if len(rows) == 1:
        return projection(rows)
    return torch.cat([projection(row) for row in rows.split(1)], dim=0)


def _group_delta(mixer, hidden, pool, layer, group, graph):
    """Group the native convolution and chunked update across independent rows."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn

    from flexengine.engine.execution.chunk_graph import native_chunk

    length = group.length
    states = pool.recurrent[:, layer]
    convolution = pool.conv[:, layer]
    slots = group.slots
    dim = mixer.head_v_dim
    x = hidden[group.span].view(-1, length, hidden.shape[-1])
    qkv = _project_rows(mixer.in_proj_qkv, x).transpose(1, 2)
    z = _project_rows(mixer.in_proj_z, x)
    beta = _project_rows(mixer.in_proj_b, x).sigmoid()
    a = _project_rows(mixer.in_proj_a, x)
    g = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)

    # A fresh slot contains arbitrary data. Read it only when extending history.
    previous = None
    if group.start:
        qkv = torch.cat((convolution.index_select(0, slots), qkv), dim=-1)
        previous = states.index_select(0, slots)
    width = convolution.shape[-1]
    if qkv.size(-1) < width:
        qkv = F.pad(qkv, (width - qkv.size(-1), 0))
    convolution.index_copy_(0, slots, qkv[..., -width:])
    mixed = causal_conv1d_fn(qkv, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias,
                             activation=mixer.activation)[..., -length:].transpose(1, 2)
    q, k, v = mixed.split((mixer.key_dim, mixer.key_dim, mixer.value_dim), dim=-1)
    ratio = mixer.num_v_heads // mixer.num_k_heads
    q, k = [t.reshape(len(x), length, -1, mixer.head_k_dim).repeat_interleave(ratio, dim=2) for t in (q, k)]
    v = v.reshape(len(x), length, -1, dim)
    # The native triangular solve can choose a different reduction at B>1.
    # Preserve its B=1 shape even when the convolution and SDPA are batched.
    core = torch.empty_like(v, memory_format=torch.contiguous_format)
    updated = states.new_empty((len(x), *states.shape[1:]))
    solve = graph.run if graph is not None else native_chunk
    for i in range(len(x)):
        row = slice(i, i + 1)
        y, new_state = solve(q[row], k[row], v[row], g[row], beta[row],
                             previous[row] if previous is not None else None)
        core[row].copy_(y)
        updated[row].copy_(new_state)
    states.index_copy_(0, slots, updated)
    gated = mixer.norm(core.reshape(-1, dim), z.reshape(-1, dim))
    return _project_rows(mixer.out_proj, gated.view(len(x), length, -1)).flatten(0, 1)


class GroupedPrefill:
    """Use the same chunked recurrence and masked SDPA as the native adapter."""

    def __init__(self, chunks, cache, rows, tables, positions, active):
        self.pool = cache.state_pool
        self.graphs = cache.chunk_graphs
        self.groups = []
        self.decode = 0
        for c in chunks:
            if len(c.input_ids) != 1 or c.start == 0:
                break
            self.decode += 1
        self.decode_slots = rows[:self.decode, 2].contiguous()
        self.active = active[:self.decode]
        self.tables = tables[:self.decode]
        self.positions = positions[:self.decode]
        page = cache.layout.block_size
        first = offset = self.decode
        for (start, size), items in groupby(chunks[first:], key=lambda c: (c.start, len(c.input_ids))):
            count = sum(1 for _ in items)
            span = slice(offset, offset + count * size)
            slots = rows[first:first + count, 2].contiguous()
            ids = torch.arange(start + size, device=positions.device)
            pages = tables[span][::size].index_select(1, ids // page)
            mask = (ids[None, :] <= positions[offset:offset + size, None])[None, None]
            self.groups.append(_Group(span, slots, size, start, pages, ids % page, mask))
            first += count
            offset = span.stop

    def mixer(self, mixer, hidden, layer):
        from flexengine.inference.kernels.hybrid_qwen import delta_decode

        parts = []
        if self.decode:
            parts.append(delta_decode(mixer, hidden[:self.decode], self.pool.conv, self.pool.recurrent,
                                      self.decode_slots, layer, self.active))
        for group in self.groups:
            parts.append(_group_delta(mixer, hidden, self.pool, layer, group, self.graphs.get(group.length)))
        return torch.cat(parts) if len(parts) > 1 else parts[0]

    def attention(self, q, gate, cache, layer):
        from flexengine.inference.kernels.paged_attention import triton_paged_decode_batch

        parts = []
        if self.decode:
            parts.append(triton_paged_decode_batch(q[:self.decode], cache, layer, self.tables,
                                                   self.positions, self.active, gate=gate[:self.decode]))
        heads, dim = q.shape[-2:]
        ratio = heads // cache.layout.kv_heads
        for group in self.groups:
            def read(pool, group=group):
                data = pool[layer, group.pages, group.offsets]
                return data.repeat_interleave(ratio, dim=2).transpose(1, 2)
            query = q[group.span].view(-1, group.length, heads, dim).transpose(1, 2)
            out = F.scaled_dot_product_attention(query, read(cache.k), read(cache.v), attn_mask=group.mask)
            # Round the attention result and the gate separately, as in the unbatched path.
            parts.append(out.transpose(1, 2).reshape(-1, heads, dim) * gate[group.span].sigmoid())
        return torch.cat(parts) if len(parts) > 1 else parts[0]
