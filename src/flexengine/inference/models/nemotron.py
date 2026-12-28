"""Nemotron Nano v2: Mamba-2, dense MLP and paged GQA blocks."""
from __future__ import annotations

from itertools import accumulate

import torch

from flexengine.inference.models.linear_state import gather_linear_states, paged_attention


class NemotronAdapter:
    hybrid = True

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

    def _attention(self, attn, hidden, chunks, positions, cache, kv_idx):
        # Full attention in Nano v2 has neither RoPE nor Q/K normalization.
        q = attn.q_proj(hidden).view(len(hidden), self.nq, self.dim)
        k = attn.k_proj(hidden).view(len(hidden), self.nkv, self.dim)
        v = attn.v_proj(hidden).view(len(hidden), self.nkv, self.dim)
        output = paged_attention(q, k, v, chunks, cache, kv_idx, positions, self.attention_backend)
        return attn.o_proj(output)

    @torch.inference_mode()
    def forward(self, chunks, cache) -> list[torch.Tensor]:
        lengths = [len(c.input_ids) for c in chunks]
        if not lengths or min(lengths) == 0:
            raise ValueError("empty forward chunks")
        ids = torch.tensor([token for c in chunks for token in c.input_ids], device=self.device)
        positions = torch.tensor(
            [c.start + i for c in chunks for i in range(len(c.input_ids))], device=self.device
        )
        states = gather_linear_states(self.config, chunks, cache)
        decoder = self.model.model
        x = decoder.embeddings(ids)
        kv_idx = 0
        # Unlike Qwen, each decoder block owns exactly one mixer and residual.
        for layer in decoder.layers:
            h = layer.norm(x.to(layer.norm.weight.dtype))
            if layer.block_type == "linear_attention":
                # Mamba updates its SSM state in place on single-token decode.
                # Never concatenate separate requests along a recurrent scan.
                output = torch.cat([
                    layer.mixer(part.unsqueeze(0), cache_params=state).squeeze(0)
                    for part, state in zip(h.split(lengths), states, strict=True)
                ])
            elif layer.block_type == "full_attention":
                output = self._attention(layer.mixer, h, chunks, positions, cache, kv_idx)
                kv_idx += 1
            else:
                output = layer.mixer(h)
            x = x + output

        ends = torch.tensor([n - 1 for n in accumulate(lengths)], device=self.device)
        last = decoder.norm_f(x.index_select(0, ends))
        return list(self.model.lm_head(last).unbind())
