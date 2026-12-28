"""Paged text decoder for dense Qwen2, Qwen3 and hybrid Qwen3.5."""
from __future__ import annotations

import torch

from flexengine.inference.models.linear_state import (
    gather_linear_states,
    pack_rows,
    paged_attention,
    run_delta,
    run_delta_decode,
)
from flexengine.inference.models.projection import project_rows
from flexengine.operations.observability.traces import nvtx


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat((-x[..., d:], x[..., :d]), dim=-1)


class QwenAdapter:
    def __init__(self, model: torch.nn.Module, device: str, rmsnorm_backend: str = "torch",
                 attention_backend: str = "blockwise"):
        self.model = model.eval()
        self.device = torch.device(device)
        self.config = model.config
        family = self.config.model_type
        if family not in ("qwen2", "qwen3", "qwen3_5_text"):
            raise ValueError(f"Unsupported Qwen text model: {family}")
        self.hybrid = family == "qwen3_5_text"
        self.batched_decode = self.hybrid and self.device.type == "cuda" and attention_backend == "triton"
        self.qk_norm = family != "qwen2"
        if self.hybrid and rmsnorm_backend != "torch":
            raise ValueError("Qwen3.5 requires its offset RMSNorm (torch backend)")
        if getattr(self.config, "use_sliding_window", False):
            raise ValueError("Sliding-window attention is not implemented")
        rope_scaling = getattr(self.config, "rope_parameters", None) or getattr(self.config, "rope_scaling", None)
        rope_type = rope_scaling.get("rope_type", rope_scaling.get("type")) if isinstance(rope_scaling, dict) else None
        if rope_scaling and rope_type != "default":
            raise ValueError("RoPE scaling is not implemented")
        self.nq = int(self.config.num_attention_heads)
        self.nkv = int(self.config.num_key_value_heads)
        self.dim = int(getattr(self.config, "head_dim", self.config.hidden_size // self.nq))
        self.layers = int(self.config.num_hidden_layers)
        if self.hybrid:
            self.layers = self.config.layer_types.count("full_attention")
        if self.nq % self.nkv:
            raise ValueError("Invalid GQA head ratio")
        self.rmsnorm_backend = rmsnorm_backend
        self.attention_backend = attention_backend
        theta = getattr(self.config, "rope_theta", None)
        if theta is None and rope_type == "default":
            theta = rope_scaling.get("rope_theta")
        theta = float(theta if theta is not None else 10000.0)
        fraction = (rope_scaling or {}).get("partial_rotary_factor", 1.0)
        self.rotary_dim = int(self.dim * fraction)
        powers = torch.arange(0, self.rotary_dim, 2, device=self.device, dtype=torch.float32)
        self.inv_freq = 1.0 / theta ** (powers / self.rotary_dim)
        self.tokenizer = None  # filled by from_pretrained or supplied externally
        if not hasattr(model, "lm_head") or not hasattr(model, "model"):
            raise ValueError("Expected a Qwen text decoder and lm_head")

    @classmethod
    def from_pretrained(cls, model_id: str, device="cuda:0", dtype="bfloat16", revision: str | None = None, **kwargs) -> QwenAdapter:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        dtype_obj = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        loader = AutoModelForCausalLM
        if config.model_type == "qwen3_5":
            # Load only the language weights of the multimodal checkpoint.
            from transformers import Qwen3_5ForCausalLM
            loader = Qwen3_5ForCausalLM
        hf = loader.from_pretrained(model_id, revision=revision, dtype=dtype_obj, trust_remote_code=False)
        hf.to(device)
        adapter = cls(hf, device, **kwargs)
        adapter.tokenizer = tokenizer
        return adapter

    def _decode_pages(self, chunks, cache):
        """Build one private-write map and padded read table per step."""
        tables = [cache.tables[c.request_id] for c in chunks]
        # Triton specializes the row stride. Keep it stable for short
        # contexts so every new page does not compile another kernel.
        width = max(32, (max(map(len, tables)) + 31) // 32 * 32)
        block_size = cache.layout.block_size
        blocks, offsets = [], []
        for c, row in zip(chunks, tables, strict=True):
            if c.start < 0 or c.start >= len(row) * block_size:
                raise IndexError("KV slots not reserved")
            block = row[c.start // block_size]
            if cache.refs[block] != 1:
                raise RuntimeError("cannot write a shared immutable KV block")
            blocks.append(block)
            offsets.append(c.start % block_size)
        packed = [row + [0] * (width - len(row)) + [b, o] for row, b, o in zip(tables, blocks, offsets, strict=True)]
        packed = torch.tensor(packed, device=self.device, dtype=torch.long)
        return packed[:, :width], packed[:, width], packed[:, width + 1], torch.ones(
            len(chunks), device=self.device, dtype=torch.bool
        )

    def _norm(self, x, layer_norm):
        if self.rmsnorm_backend == "triton":
            from flexengine.inference.kernels.rmsnorm import triton_rmsnorm
            return triton_rmsnorm(x.contiguous(), layer_norm.weight, layer_norm.variance_epsilon)
        return layer_norm(x)

    def _rope_factors(self, positions, dtype):
        freqs = positions.float().unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)

    def _rope(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        cos, sin = self._rope_factors(positions, q.dtype)

        def rotate(t):
            part = t[..., :self.rotary_dim]
            rotated = part * cos + rotate_half(part) * sin
            if self.rotary_dim == self.dim:
                return rotated
            return torch.cat((rotated, t[..., self.rotary_dim:]), dim=-1)

        return rotate(q), rotate(k)

    def _project(self, att, h, positions, *, graph_rope=None):
        q = att.q_proj(h).view(len(h), self.nq, -1)
        gate = None
        if self.hybrid:
            q, gate = q.chunk(2, dim=-1)
        k = att.k_proj(h).view(len(h), self.nkv, self.dim)
        v = att.v_proj(h).view(len(h), self.nkv, self.dim)
        if graph_rope is not None:
            from flexengine.inference.kernels.qwen_graph import decode_norm

            return decode_norm(q, att.q_norm, graph_rope), decode_norm(k, att.k_norm, graph_rope), v, gate
        if self.qk_norm:
            q, k = att.q_norm(q), att.k_norm(k)
        q, k = self._rope(q, k, positions)
        return q, k, v, gate

    @torch.inference_mode()
    def forward(self, chunks, cache) -> list[torch.Tensor | None]:
        """chunks: list of objects with request_id, input_ids, start.

        Each request owns independent positions and KV pages; projections/MLP
        process all new tokens in a single matrix batch per layer. Cached
        rows can share a launch with distinct page tables and mixer states.
        """
        lengths = [len(c.input_ids) for c in chunks]
        if not chunks or any(n < 1 for n in lengths):
            raise ValueError("empty forward chunks")
        ids = torch.tensor([t for c in chunks for t in c.input_ids], device=self.device, dtype=torch.long)
        positions = torch.tensor([pos for c in chunks for pos in range(c.start, c.start + len(c.input_ids))],
                                 device=self.device, dtype=torch.long)
        with nvtx(f"executor/embeddings n={len(ids)}"):
            x = self.model.model.embed_tokens(ids)
        states = gather_linear_states(self.config, chunks, cache) if self.hybrid else None
        # Singletons after a prefill (or fresh singletons) must retain
        # native one-token attention and recurrence in grouped mode.
        grouped_safe = True
        if self.hybrid and cache.grouped_prefill:
            seen_prefill = False
            for c, length in zip(chunks, lengths, strict=True):
                if length == 1 and (seen_prefill or not c.start):
                    grouped_safe = False
                    break
                seen_prefill |= length > 1
        if (self.hybrid and grouped_safe and cache.packed_prefill and cache.hybrid_kernels and self.batched_decode
                and max(lengths) > 1 and len(ids) <= 4096
                and max(c.start + n for c, n in zip(chunks, lengths, strict=True)) <= 2048):
            return self._packed_forward(chunks, cache, states, x, positions)
        # The planner places decodes before prefills. Batch the cached
        # single-token prefix only. Preserve the order for every other plan.
        rows = 0
        if self.hybrid and self.batched_decode and cache.batched_decode and self.attention_backend == "triton":
            for c, state in zip(chunks, states, strict=True):
                if len(c.input_ids) != 1 or c.start <= 0 or not state.has_previous_state():
                    break
                rows += 1
        direct = bool(rows and cache.hybrid_kernels and cache.state_pool is not None)
        if direct:
            from flexengine.inference.kernels.hybrid_qwen import delta_decode

            pool = cache.state_pool
            slots = [state.slot.id for state in states[:rows]]
            if len(set(slots)) != rows:
                raise ValueError("duplicate decode slot")
            slot_ids = torch.tensor(slots, device=self.device, dtype=torch.long)
        if rows:
            if len({c.request_id for c in chunks}) != len(chunks):
                raise ValueError("duplicate request in cached decode batch")
            from flexengine.inference.kernels.paged_attention import triton_paged_decode_batch
            tables, blocks, offsets, active = self._decode_pages(chunks[:rows], cache)
            decode_states, other_states = states[:rows], states[rows:]
            remainder, other_lengths = chunks[rows:], lengths[rows:]
        idx = linear_idx = -1
        for layer in self.model.model.layers:
            if self.hybrid and layer.block_type == "linear_attention":
                # Never convolve across request boundaries. The original layer index
                # addresses recurrent state, while idx counts only physical KV layers.
                h = self._norm(x, layer.input_layernorm)
                linear_idx += 1
                if direct or rows > 1:
                    if direct:
                        mixed = delta_decode(layer.linear_attn, h[:rows], pool.conv, pool.recurrent,
                                             slot_ids, linear_idx, active)
                    else:
                        mixed = run_delta_decode(layer, h[:rows], decode_states)
                    if remainder:
                        tail = run_delta(layer, h[rows:], other_lengths, other_states)
                        mixed = torch.cat((mixed, tail))
                else:
                    mixed = run_delta(layer, h, lengths, states)
                x = x + mixed
                x = x + layer.mlp(self._norm(x, layer.post_attention_layernorm))
                continue
            idx += 1
            with nvtx(f"layer/{idx}/qkv"):
                h = self._norm(x, layer.input_layernorm)
                att = layer.self_attn
                q, k, v, gate = self._project(att, h, positions)
            if rows:
                cache.k[idx, blocks, offsets] = k[:rows]
                cache.v[idx, blocks, offsets] = v[:rows]
                output = triton_paged_decode_batch(
                    q[:rows], cache, idx, tables, positions[:rows], active, gate=gate[:rows] if direct else None
                ).flatten(1)
                if remainder:
                    tail = paged_attention(q[rows:], k[rows:], v[rows:], remainder, cache, idx,
                                           positions[rows:], self.attention_backend)
                    if direct:
                        tail = tail * gate[rows:].reshape_as(tail).sigmoid()
                    output = torch.cat((output, tail))
                if direct:
                    gate = None
            elif self.attention_backend == "flashinfer" and all(n == 1 for n in lengths):
                from flexengine.inference.attention.flashinfer_backend import flashinfer_paged_decode_batch

                max_blocks = max(len(cache.tables[c.request_id]) for c in chunks)
                tables = torch.zeros((len(chunks), max_blocks), dtype=torch.long, device=self.device)
                for row, c in enumerate(chunks):
                    cache.write(idx, c.request_id, c.start, k[row : row + 1], v[row : row + 1])
                    table = cache.tables[c.request_id]
                    tables[row, :len(table)] = torch.tensor(table, dtype=torch.long, device=self.device)
                batched = flashinfer_paged_decode_batch(
                    q, cache, idx, tables, positions, torch.ones(len(chunks), device=self.device)
                )
                output = batched.reshape(len(ids), self.nq * self.dim)
            else:
                fallback_backend = "materialized" if self.attention_backend == "flashinfer" else self.attention_backend
                output = paged_attention(q, k, v, chunks, cache, idx, positions, fallback_backend)
            with nvtx(f"layer/{idx}/mlp"):
                if gate is not None:
                    output = output * gate.reshape_as(output).sigmoid()
                x = x + att.o_proj(output)
                x = x + layer.mlp(self._norm(x, layer.post_attention_layernorm))
        # Compute vocabulary projection only on the last token of each chunk.
        ends = torch.tensor([sum(lengths[:j + 1]) - 1 for j in range(len(lengths))],
                            device=self.device, dtype=torch.long)
        if direct:
            cache.hybrid_kernel_steps += 1
        if rows > 1:
            cache.batched_decode_steps += 1
            if remainder:
                cache.mixed_decode_steps += 1
        return project_rows(x, ends, lambda h: self._norm(h, self.model.model.norm), self.model.lm_head, cache)

    def _packed_forward(self, chunks, cache, states, x, positions):
        """Share the GEMMs across ragged rows without merging sequence histories."""
        from flexengine.inference.kernels.packed_qwen import delta_chunks
        from flexengine.inference.kernels.paged_attention import scatter_decode_kv, triton_paged_decode_batch

        plan = pack_rows(chunks, states, cache)
        rows, token_meta, tables, active, ends = plan
        grouped = None
        if cache.grouped_prefill:
            from flexengine.inference.models.grouped_qwen import GroupedPrefill
            grouped = GroupedPrefill(chunks, cache, rows, tables, positions, active)
        pool = cache.state_pool
        linear_idx = full_idx = 0
        for layer in self.model.model.layers:
            h = self._norm(x, layer.input_layernorm)
            if layer.block_type == "linear_attention":
                if grouped is None:
                    x = x + delta_chunks(layer.linear_attn, h, pool, linear_idx, rows, token_meta)
                else:
                    x = x + grouped.mixer(layer.linear_attn, h, linear_idx)
                linear_idx += 1
            else:
                att = layer.self_attn
                q, k, v, gate = self._project(att, h, positions)
                scatter_decode_kv(k, v, cache, full_idx, tables, positions, active)
                # Each token sees only its own table through its absolute causal position.
                if grouped is None:
                    output = triton_paged_decode_batch(q, cache, full_idx, tables, positions, active, gate=gate)
                else:
                    output = grouped.attention(q, gate, cache, full_idx)
                x = x + att.o_proj(output.flatten(1))
                full_idx += 1
            x = x + layer.mlp(self._norm(x, layer.post_attention_layernorm))
        for state in states:
            state.mark_initialized()
        cache.hybrid_kernel_steps += 1
        cache.packed_prefill_steps += 1
        cache.grouped_prefill_steps += int(grouped is not None)
        decode = sum(c.start > 0 and len(c.input_ids) == 1 for c in chunks)
        cache.batched_decode_steps += int(decode > 1)
        cache.mixed_decode_steps += int(0 < decode < len(chunks))
        return project_rows(x, ends, lambda h: self._norm(h, self.model.model.norm), self.model.lm_head, cache)

    @torch.inference_mode()
    def decode_slots(self, input_ids, positions, block_tables, slot_ids, active_mask, cache, *, graph_optimized=False):
        """Replay-safe decode. All writes depend on the device-side active mask."""
        from flexengine.inference.kernels.hybrid_qwen import delta_decode
        from flexengine.inference.kernels.paged_attention import scatter_decode_kv, triton_paged_decode_batch

        active = active_mask.bool()
        pool = cache.state_pool
        x = self.model.model.embed_tokens(input_ids)
        norm, rope = self._norm, None
        if graph_optimized:
            from flexengine.inference.kernels.qwen_graph import decode_norm

            norm = decode_norm
            # One set of factors per graph launch, shared by all full attention layers.
            rope = self._rope_factors(positions, x.dtype)
        full_idx = linear_idx = 0
        for layer in self.model.model.layers:
            h = norm(x, layer.input_layernorm)
            if layer.block_type == "linear_attention":
                x = x + delta_decode(layer.linear_attn, h, pool.conv, pool.recurrent, slot_ids, linear_idx, active)
                linear_idx += 1
            else:
                att = layer.self_attn
                q, k, v, gate = self._project(att, h, positions, graph_rope=rope)
                scatter_decode_kv(k, v, cache, full_idx, block_tables, positions, active)
                output = triton_paged_decode_batch(q, cache, full_idx, block_tables, positions, active, gate=gate)
                x = x + att.o_proj(output.flatten(1))
                full_idx += 1
            x = x + layer.mlp(norm(x, layer.post_attention_layernorm))
        return self.model.lm_head(norm(x, self.model.model.norm))

    @torch.inference_mode()
    def decode_static(self, input_ids, positions, block_tables, active_mask, cache) -> torch.Tensor:
        """Graph-compatible one-token decode over fixed padded batch tensors."""
        if self.hybrid:
            raise ValueError("Qwen3.5 requires request-local recurrent state")
        batch = input_ids.shape[0]
        if input_ids.ndim != 1 or positions.shape != (batch,) or active_mask.shape != (batch,):
            raise ValueError("invalid static decode inputs")
        block_size = cache.layout.block_size
        max_tokens = block_tables.shape[1] * block_size
        rows = torch.arange(batch, device=self.device)
        active = active_mask.bool()
        x = self.model.model.embed_tokens(input_ids)
        for idx, layer in enumerate(self.model.model.layers):
            h = self._norm(x, layer.input_layernorm)
            att = layer.self_attn
            q, k, v, _ = self._project(att, h, positions)
            block_ids = block_tables[rows, positions // block_size]
            offsets = positions % block_size
            old_k = cache.k[idx, block_ids, offsets]
            old_v = cache.v[idx, block_ids, offsets]
            cache.k[idx, block_ids, offsets] = torch.where(active[:, None, None], k, old_k)
            cache.v[idx, block_ids, offsets] = torch.where(active[:, None, None], v, old_v)

            if self.attention_backend == "triton":
                from flexengine.inference.kernels.paged_attention import triton_paged_decode_batch
                output = triton_paged_decode_batch(q, cache, idx, block_tables, positions, active_mask)
            elif self.attention_backend == "flashinfer":
                from flexengine.inference.attention.flashinfer_backend import flashinfer_paged_decode_batch
                output = flashinfer_paged_decode_batch(q, cache, idx, block_tables, positions, active_mask)
            else:
                token_positions = torch.arange(max_tokens, device=self.device)
                table_columns = token_positions // block_size
                token_offsets = token_positions % block_size
                pages = block_tables[:, table_columns]
                keys = cache.k[idx, pages, token_offsets]
                values = cache.v[idx, pages, token_offsets]
                keys = keys.repeat_interleave(self.nq // self.nkv, dim=2)
                values = values.repeat_interleave(self.nq // self.nkv, dim=2)
                scores = torch.einsum("bhd,bthd->bht", q.float(), keys.float()) / self.dim**0.5
                valid = (token_positions[None, :] <= positions[:, None]) & active[:, None]
                scores = scores.masked_fill(~valid[:, None, :], -1e4)
                weights = torch.softmax(scores, dim=-1) * active[:, None, None]
                output = torch.einsum("bht,bthd->bhd", weights.to(values.dtype), values)
            x = x + att.o_proj(output.reshape(batch, self.nq * self.dim))
            x = x + layer.mlp(self._norm(x, layer.post_attention_layernorm))
        x = self._norm(x, self.model.model.norm)
        return self.model.lm_head(x) * active[:, None]


# Compatibility with existing scripts.
Qwen2Adapter = QwenAdapter
