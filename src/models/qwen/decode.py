"""Qwen dense and recurrent decode on preallocated CUDA Graph buffers."""
from __future__ import annotations

import torch


@torch.inference_mode()
def decode_slots(adapter, input_ids, positions, block_tables, slot_ids, active_mask, cache, *, graph_optimized=False):
    """Replay-safe decode. All writes depend on the device-side active mask."""
    from flexengine.kernels.attention.paged_attention import scatter_decode_kv, triton_paged_decode_batch
    from flexengine.kernels.deltanet.hybrid_qwen import delta_decode

    active = active_mask.bool()
    pool = cache.state_pool
    x = adapter.model.model.embed_tokens(input_ids)
    norm, rope = adapter._norm, None
    if graph_optimized:
        from flexengine.kernels.deltanet.qwen_graph import decode_norm

        norm = decode_norm
        # One set of factors per graph launch, shared by all full attention layers.
        rope = adapter._rope_factors(positions, x.dtype)
    full_idx = linear_idx = 0
    for layer in adapter.model.model.layers:
        h = norm(x, layer.input_layernorm)
        if layer.block_type == "linear_attention":
            x = x + delta_decode(layer.linear_attn, h, pool.conv, pool.recurrent, slot_ids, linear_idx, active)
            linear_idx += 1
        else:
            att = layer.self_attn
            q, k, v, gate = adapter._project(att, h, positions, graph_rope=rope)
            scatter_decode_kv(k, v, cache, full_idx, block_tables, positions, active)
            output = triton_paged_decode_batch(q, cache, full_idx, block_tables, positions, active, gate=gate)
            x = x + att.o_proj(output.flatten(1))
            full_idx += 1
        x = x + layer.mlp(norm(x, layer.post_attention_layernorm))
    return adapter.model.lm_head(norm(x, adapter.model.model.norm))


@torch.inference_mode()
def decode_static(adapter, input_ids, positions, block_tables, active_mask, cache) -> torch.Tensor:
    """Graph-compatible one-token decode over fixed padded batch tensors."""
    if adapter.hybrid:
        raise ValueError("Qwen3.5 requires request-local recurrent state")
    batch = input_ids.shape[0]
    if input_ids.ndim != 1 or positions.shape != (batch,) or active_mask.shape != (batch,):
        raise ValueError("invalid static decode inputs")
    block_size = cache.layout.block_size
    max_tokens = block_tables.shape[1] * block_size
    rows = torch.arange(batch, device=adapter.device)
    active = active_mask.bool()
    x = adapter.model.model.embed_tokens(input_ids)
    for idx, layer in enumerate(adapter.model.model.layers):
        h = adapter._norm(x, layer.input_layernorm)
        att = layer.self_attn
        q, k, v, _ = adapter._project(att, h, positions)
        block_ids = block_tables[rows, positions // block_size]
        offsets = positions % block_size
        old_k = cache.k[idx, block_ids, offsets]
        old_v = cache.v[idx, block_ids, offsets]
        cache.k[idx, block_ids, offsets] = torch.where(active[:, None, None], k, old_k)
        cache.v[idx, block_ids, offsets] = torch.where(active[:, None, None], v, old_v)

        if adapter.attention_backend == "triton":
            from flexengine.kernels.attention.paged_attention import triton_paged_decode_batch
            output = triton_paged_decode_batch(q, cache, idx, block_tables, positions, active_mask)
        elif adapter.attention_backend == "flashinfer":
            from flexengine.kernels.attention.flashinfer_backend import flashinfer_paged_decode_batch
            output = flashinfer_paged_decode_batch(q, cache, idx, block_tables, positions, active_mask)
        else:
            token_positions = torch.arange(max_tokens, device=adapter.device)
            table_columns = token_positions // block_size
            token_offsets = token_positions % block_size
            pages = block_tables[:, table_columns]
            keys = cache.k[idx, pages, token_offsets]
            values = cache.v[idx, pages, token_offsets]
            keys = keys.repeat_interleave(adapter.nq // adapter.nkv, dim=2)
            values = values.repeat_interleave(adapter.nq // adapter.nkv, dim=2)
            scores = torch.einsum("bhd,bthd->bht", q.float(), keys.float()) / adapter.dim**0.5
            valid = (token_positions[None, :] <= positions[:, None]) & active[:, None]
            scores = scores.masked_fill(~valid[:, None, :], -1e4)
            weights = torch.softmax(scores, dim=-1) * active[:, None, None]
            output = torch.einsum("bht,bthd->bhd", weights.to(values.dtype), values)
        x = x + att.o_proj(output.reshape(batch, adapter.nq * adapter.dim))
        x = x + layer.mlp(adapter._norm(x, layer.post_attention_layernorm))
    x = adapter._norm(x, adapter.model.model.norm)
    return adapter.model.lm_head(x) * active[:, None]
