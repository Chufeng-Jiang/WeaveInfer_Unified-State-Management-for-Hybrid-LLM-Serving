"""Qwen3.5 mixed and grouped prefill. Return hidden rows and the final token indices."""
from __future__ import annotations

from weaveinfer.models.linear_state import pack_rows


def packed_forward(adapter, chunks, cache, states, x, positions, execution):
    """Share the GEMMs across ragged rows without merging sequence histories."""
    from weaveinfer.kernels.attention.paged_attention import scatter_decode_kv, triton_paged_decode_batch
    from weaveinfer.kernels.deltanet.packed_qwen import delta_chunks

    plan = pack_rows(chunks, states, cache)
    rows, token_meta, tables, active, ends = plan
    grouped = None
    if execution.capabilities.grouped_prefill:
        from weaveinfer.models.qwen.grouped import GroupedPrefill
        grouped = GroupedPrefill(chunks, cache, rows, tables, positions, active, execution.chunk_graphs)
    pool = cache.state_pool
    linear_idx = full_idx = 0
    for layer in adapter.model.model.layers:
        h = adapter._norm(x, layer.input_layernorm)
        if layer.block_type == "linear_attention":
            if grouped is None:
                x = x + delta_chunks(layer.linear_attn, h, pool, linear_idx, rows, token_meta)
            else:
                x = x + grouped.mixer(layer.linear_attn, h, linear_idx)
            linear_idx += 1
        else:
            att = layer.self_attn
            q, k, v, gate = adapter._project(att, h, positions)
            scatter_decode_kv(k, v, cache, full_idx, tables, positions, active)
            # Each token sees only its own table through its absolute causal position.
            if grouped is None:
                output = triton_paged_decode_batch(q, cache, full_idx, tables, positions, active, gate=gate)
            else:
                output = grouped.attention(q, gate, cache, full_idx)
            x = x + att.o_proj(output.flatten(1))
            full_idx += 1
        x = x + layer.mlp(adapter._norm(x, layer.post_attention_layernorm))
    for state in states:
        state.mark_initialized()
    execution.hybrid_kernel_steps += 1
    execution.packed_prefill_steps += 1
    execution.grouped_prefill_steps += int(grouped is not None)
    decode = sum(c.start > 0 and len(c.input_ids) == 1 for c in chunks)
    execution.batched_decode_steps += int(decode > 1)
    execution.mixed_decode_steps += int(0 < decode < len(chunks))
    return x, ends
