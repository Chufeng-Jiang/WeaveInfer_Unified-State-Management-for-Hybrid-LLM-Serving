"""Nemotron Nano v2: Mamba-2, dense MLP and paged GQA blocks."""
from __future__ import annotations

import torch

from flexengine.models.batch import SlotAdapter
from flexengine.models.slot_rows import slot_attention


class NemotronAdapter(SlotAdapter):
    def __init__(self, model, device, rmsnorm_backend="torch", attention_backend="blockwise"):
        self.config = model.config
        self.device = torch.device(device)
        if self.config.model_type != "nemotron_h":
            raise ValueError("Expected a Nemotron-H text decoder")
        if rmsnorm_backend != "torch":
            raise ValueError("Nemotron-H requires the torch RMSNorm backend")
        if set(self.config.layer_types) != {"linear_attention", "full_attention", "mlp"}:
            raise ValueError("Expected dense Nemotron-H with Mamba-2, full attention and MLP blocks")
        self.layers = self.config.layer_types.count("full_attention")
        self.nq = self.config.num_attention_heads
        self.nkv = self.config.num_key_value_heads
        self.dim = self.config.head_dim
        self.model = model.eval()
        self.attention_backend = attention_backend
        self.tokenizer = None
        self.final_norm = self.model.model.norm_f

    @classmethod
    def from_pretrained(cls, model_id, device="cuda:0", dtype="bfloat16", revision=None,
                        rmsnorm_backend="torch", attention_backend="blockwise"):
        from transformers import AutoTokenizer, NemotronHForCausalLM

        precision = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        # The native loader remaps the official backbone.* names to model.*.
        model = NemotronHForCausalLM.from_pretrained(model_id, revision=revision, dtype=precision)
        adapter = cls(model.to(device), device, rmsnorm_backend, attention_backend)
        adapter.tokenizer = tokenizer
        return adapter

    def _attention(self, attn, hidden, chunks, positions, cache, kv_idx, rows):
        # Full attention in Nano v2 has neither RoPE nor Q/K normalization.
        q = attn.q_proj(hidden).view(len(hidden), self.nq, self.dim)
        k = attn.k_proj(hidden).view(len(hidden), self.nkv, self.dim)
        v = attn.v_proj(hidden).view(len(hidden), self.nkv, self.dim)
        output = slot_attention(q, k, v, chunks, cache, kv_idx, positions, self.attention_backend, rows)
        return attn.o_proj(output)

    def _layers(self, ids, positions, cache, rows, chunks=(), lengths=(), states=()):
        count = len(rows.ids) if rows else 0
        linear_idx = 0
        decoder = self.model.model
        x = decoder.embeddings(ids)
        kv_idx = 0
        # Unlike Qwen, each decoder block owns exactly one mixer and residual.
        for layer in decoder.layers:
            h = layer.norm(x.to(layer.norm.weight.dtype))
            if layer.block_type == "linear_attention":
                parts = []
                if rows:
                    from flexengine.kernels.mamba.hybrid_mamba import mamba_decode

                    pool = cache.state_pool
                    parts.append(mamba_decode(layer.mixer, h[:count], pool.conv, pool.recurrent,
                                              rows.ids, linear_idx, rows.active))
                # Multi-token and uninitialized rows must retain their own
                # chunk-scan histories, including when packed after decodes.
                if count < len(h):
                    parts.extend(
                        layer.mixer(part.unsqueeze(0), cache_params=state).squeeze(0)
                        for part, state in zip(h[count:].split(lengths[count:]), states[count:], strict=True)
                    )
                output = parts[0] if len(parts) == 1 else torch.cat(parts)
                linear_idx += 1
            elif layer.block_type == "full_attention":
                output = self._attention(layer.mixer, h, chunks, positions, cache, kv_idx, rows)
                kv_idx += 1
            else:
                output = layer.mixer(h)
            x = x + output
        return x
