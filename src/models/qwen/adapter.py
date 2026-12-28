"""Paged text decoder for dense Qwen2, Qwen3 and hybrid Qwen3.5."""
from __future__ import annotations

import torch

from flexengine.execution.capabilities import QWEN_HYBRID, can_pack_batch
from flexengine.execution.state import BatchExecution
from flexengine.models.batch import batch_inputs, last_indices
from flexengine.models.linear_state import (
    gather_linear_states,
    paged_attention,
    run_delta,
    run_delta_decode,
)
from flexengine.models.projection import project_rows
from flexengine.models.qwen.decode import decode_slots, decode_static
from flexengine.models.qwen.prefill import packed_forward
from flexengine.observability.traces import nvtx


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
        self.hybrid = family == QWEN_HYBRID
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
            from flexengine.kernels.normalization.rmsnorm import triton_rmsnorm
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
            from flexengine.kernels.deltanet.qwen_graph import decode_norm

            return decode_norm(q, att.q_norm, graph_rope), decode_norm(k, att.k_norm, graph_rope), v, gate
        if self.qk_norm:
            q, k = att.q_norm(q), att.k_norm(k)
        q, k = self._rope(q, k, positions)
        return q, k, v, gate

    @torch.inference_mode()
    def forward(self, chunks, cache, batch: BatchExecution) -> list[torch.Tensor | None]:
        """chunks: list of objects with request_id, input_ids, start.

        Each request owns independent positions and KV pages; projections/MLP
        process all new tokens in a single matrix batch per layer. Cached
        rows can share a launch with distinct page tables and mixer states.
        """
        lengths, ids, positions = batch_inputs(chunks, self.device)
        with nvtx(f"executor/embeddings n={len(ids)}"):
            x = self.model.model.embed_tokens(ids)
        states = gather_linear_states(self.config, chunks, cache) if self.hybrid else None
        if self.hybrid and can_pack_batch(batch.state.capabilities, chunks, lengths):
            x, ends = self._packed_forward(chunks, cache, states, x, positions, batch.state)
        else:
            x = self._eager_forward(chunks, cache, states, x, positions, lengths, batch.state)
            ends = last_indices(lengths, self.device)
        return project_rows(x, ends, lambda h: self._norm(h, self.model.model.norm), self.model.lm_head, batch)

    def _eager_forward(self, chunks, cache, states, x, positions, lengths, execution):
        features = execution.capabilities
        # The planner places decodes before prefills. Batch the cached
        # single-token prefix only. Preserve the order for every other plan.
        rows = 0
        if self.hybrid and features.batch_linear:
            for c, state in zip(chunks, states, strict=True):
                if len(c.input_ids) != 1 or c.start <= 0 or not state.has_previous_state():
                    break
                rows += 1
        direct = bool(rows and features.direct_slots and cache.state_pool is not None)
        if direct:
            from flexengine.kernels.deltanet.hybrid_qwen import delta_decode

            pool = cache.state_pool
            slots = [state.slot.id for state in states[:rows]]
            if len(set(slots)) != rows:
                raise ValueError("duplicate decode slot")
            slot_ids = torch.tensor(slots, device=self.device, dtype=torch.long)
        if rows:
            if len({c.request_id for c in chunks}) != len(chunks):
                raise ValueError("duplicate request in cached decode batch")
            from flexengine.kernels.attention.paged_attention import triton_paged_decode_batch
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
                from flexengine.kernels.attention.flashinfer_backend import flashinfer_paged_decode_batch

                max_blocks = max(len(cache.tables[c.request_id]) for c in chunks)
                tables = torch.zeros((len(chunks), max_blocks), dtype=torch.long, device=self.device)
                for row, c in enumerate(chunks):
                    cache.write(idx, c.request_id, c.start, k[row : row + 1], v[row : row + 1])
                    table = cache.tables[c.request_id]
                    tables[row, :len(table)] = torch.tensor(table, dtype=torch.long, device=self.device)
                batched = flashinfer_paged_decode_batch(
                    q, cache, idx, tables, positions, torch.ones(len(chunks), device=self.device)
                )
                output = batched.reshape(len(x), self.nq * self.dim)
            else:
                fallback_backend = "materialized" if self.attention_backend == "flashinfer" else self.attention_backend
                output = paged_attention(q, k, v, chunks, cache, idx, positions, fallback_backend)
            with nvtx(f"layer/{idx}/mlp"):
                if gate is not None:
                    output = output * gate.reshape_as(output).sigmoid()
                x = x + att.o_proj(output)
                x = x + layer.mlp(self._norm(x, layer.post_attention_layernorm))
        if direct:
            execution.hybrid_kernel_steps += 1
        if rows > 1:
            execution.batched_decode_steps += 1
            if remainder:
                execution.mixed_decode_steps += 1
        return x

    def _packed_forward(self, chunks, cache, states, x, positions, execution):
        # Kept as an override point for the mixed-precision probes.
        return packed_forward(self, chunks, cache, states, x, positions, execution)

    def decode_slots(self, input_ids, positions, block_tables, slot_ids, active_mask, cache):
        # Fast normalization requires the stock BF16 Qwen3.5 implementation.
        fast = type(self) is QwenAdapter and self.hybrid and self.model.model.norm.weight.dtype == torch.bfloat16
        return decode_slots(self, input_ids, positions, block_tables, slot_ids, active_mask, cache,
                            graph_optimized=fast)

    def decode_static(self, input_ids, positions, block_tables, active_mask, cache) -> torch.Tensor:
        return decode_static(self, input_ids, positions, block_tables, active_mask, cache)
