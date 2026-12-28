"""Paged text decoder for dense Qwen2, Qwen3 and hybrid Qwen3.5."""
from __future__ import annotations

import torch

from flexengine.inference.models.linear_state import gather_linear_states, paged_attention, run_delta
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

    def _norm(self, x, layer_norm):
        if self.rmsnorm_backend == "triton":
            from flexengine.inference.kernels.rmsnorm import triton_rmsnorm
            return triton_rmsnorm(x.contiguous(), layer_norm.weight, layer_norm.variance_epsilon)
        return layer_norm(x)

    def _rope(self, q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor):
        freqs = positions.float().unsqueeze(1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos, sin = emb.cos().to(q.dtype).unsqueeze(1), emb.sin().to(q.dtype).unsqueeze(1)

        def rotate(t):
            part = t[..., :self.rotary_dim]
            rotated = part * cos + rotate_half(part) * sin
            if self.rotary_dim == self.dim:
                return rotated
            return torch.cat((rotated, t[..., self.rotary_dim:]), dim=-1)

        return rotate(q), rotate(k)

    def _project(self, att, h, positions):
        q = att.q_proj(h).view(len(h), self.nq, -1)
        gate = None
        if self.hybrid:
            q, gate = q.chunk(2, dim=-1)
        k = att.k_proj(h).view(len(h), self.nkv, self.dim)
        v = att.v_proj(h).view(len(h), self.nkv, self.dim)
        if self.qk_norm:
            q, k = att.q_norm(q), att.k_norm(k)
        q, k = self._rope(q, k, positions)
        return q, k, v, gate

    @torch.inference_mode()
    def forward(self, chunks, cache) -> list[torch.Tensor]:
        """chunks: list of objects with request_id, input_ids, start.

        Each request owns independent positions and KV pages; projections/MLP
        process all new tokens in a single matrix batch per layer. Attention
        loops over requests to avoid cross-request leakage.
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
        idx = -1
        for layer in self.model.model.layers:
            if self.hybrid and layer.block_type == "linear_attention":
                # Never convolve across request boundaries. The original layer index
                # addresses recurrent state, while idx counts only physical KV layers.
                h = self._norm(x, layer.input_layernorm)
                x = x + run_delta(layer, h, lengths, states)
                x = x + layer.mlp(self._norm(x, layer.post_attention_layernorm))
                continue
            idx += 1
            with nvtx(f"layer/{idx}/qkv"):
                h = self._norm(x, layer.input_layernorm)
                att = layer.self_attn
                q, k, v, gate = self._project(att, h, positions)
            if self.attention_backend == "flashinfer" and all(n == 1 for n in lengths):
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
        x_last = self._norm(x.index_select(0, ends), self.model.model.norm)
        logits = self.model.lm_head(x_last)
        return [logits[j] for j in range(len(lengths))]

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
