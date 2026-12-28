"""OLMo Hybrid text decoder with request-private DeltaNet and paged attention."""
from __future__ import annotations

from itertools import accumulate

import torch

from flexengine.inference.models.linear_state import gather_linear_states, run_delta
from flexengine.inference.models.projection import project_rows
from flexengine.inference.models.slot_rows import SlotRows, slot_attention


class OlmoAdapter:
    hybrid = True

    def __init__(self, model, device, rmsnorm_backend="torch", attention_backend="blockwise"):
        self.model = model.eval()
        self.config = model.config
        if self.config.model_type != "olmo_hybrid":
            raise ValueError("Expected an OLMo Hybrid causal language model")
        if rmsnorm_backend != "torch":
            raise ValueError("OLMo Hybrid requires the torch normalization backend")
        self.device = torch.device(device)
        self.attention_backend = attention_backend
        self.nq = self.config.num_attention_heads
        self.nkv = self.config.num_key_value_heads
        self.dim = getattr(self.config, "head_dim", self.config.hidden_size // self.nq)
        self.layers = self.config.layer_types.count("full_attention")
        self.tokenizer = None

    @classmethod
    def from_pretrained(cls, model_id, device="cuda:0", dtype="bfloat16", revision=None, **kwargs):
        from transformers import AutoTokenizer, OlmoHybridForCausalLM

        dtype_obj = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[dtype]
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        model = OlmoHybridForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype_obj)
        adapter = cls(model.to(device), device, **kwargs)
        adapter.tokenizer = tokenizer
        return adapter

    def _attention(self, att, x, chunks, cache, page_layer, positions, rotary, rows):
        # OLMo normalizes across all heads together, before splitting them.
        q = att.q_norm(att.q_proj(x)).view(len(x), self.nq, self.dim)
        k = att.k_norm(att.k_proj(x)).view(len(x), self.nkv, self.dim)
        v = att.v_proj(x).view(len(x), self.nkv, self.dim)
        if rotary is not None:
            from transformers.models.olmo_hybrid.modeling_olmo_hybrid import apply_rotary_pos_emb

            cos, sin = rotary
            q, k = apply_rotary_pos_emb(q, k, cos[0], sin[0], unsqueeze_dim=1)

        mixed = slot_attention(q, k, v, chunks, cache, page_layer, positions, self.attention_backend, rows)
        return att.o_proj(mixed)

    @torch.inference_mode()
    def forward(self, chunks, cache):
        lengths = [len(c.input_ids) for c in chunks]
        if not lengths or min(lengths) == 0:
            raise ValueError("empty forward chunks")
        states = gather_linear_states(self.config, chunks, cache)
        ids = torch.tensor([t for c in chunks for t in c.input_ids], device=self.device, dtype=torch.long)
        positions = torch.tensor([c.start + i for c in chunks for i in range(len(c.input_ids))],
                                 device=self.device, dtype=torch.long)
        rows = SlotRows.from_chunks(chunks, states, cache, self.attention_backend, self.config.hidden_act)
        x = self._layers(ids, positions, cache, rows, chunks, lengths, states)
        ends = torch.tensor([i - 1 for i in accumulate(lengths)], device=self.device, dtype=torch.long)
        if rows:
            rows.record(cache, len(chunks))
        return project_rows(x, ends, self.model.model.norm, self.model.lm_head, cache)

    @torch.inference_mode()
    def decode_slots(self, input_ids, positions, block_tables, slot_ids, active_mask, cache):
        rows = SlotRows(slot_ids, active_mask.bool(), block_tables)
        hidden = self._layers(input_ids, positions, cache, rows)
        return self.model.lm_head(self.model.model.norm(hidden))

    def _layers(self, ids, positions, cache, rows, chunks=(), lengths=(), states=()):
        count = len(rows.ids) if rows else 0
        linear_idx = 0
        decoder = self.model.model
        x = decoder.embed_tokens(ids)
        # The official 7B checkpoint has no rotary embedding.
        rotary = decoder.rotary_emb(x, positions[None]) if decoder.rotary_emb is not None else None
        page_layer = 0
        for kind, layer in zip(self.config.layer_types, decoder.layers, strict=True):
            if kind == "linear_attention":
                h = layer.input_layernorm(x)
                if rows:
                    from flexengine.inference.kernels.hybrid_qwen import delta_decode

                    pool = cache.state_pool
                    output = delta_decode(layer.linear_attn, h[:count], pool.conv, pool.recurrent,
                                          rows.ids, linear_idx, rows.active)
                    if count < len(h):
                        tail = run_delta(layer, h[count:], lengths[count:], states[count:])
                        output = torch.cat((output, tail))
                else:
                    output = run_delta(layer, h, lengths, states)
                x = x + output
                linear_idx += 1
                x = x + layer.mlp(layer.post_attention_layernorm(x))
            else:
                # Full attention layers normalize after their projections, unlike the DeltaNet layers.
                mixed = self._attention(layer.self_attn, x, chunks, cache, page_layer, positions, rotary, rows)
                x = x + layer.post_attention_layernorm(mixed)
                x = x + layer.post_feedforward_layernorm(layer.mlp(x))
                page_layer += 1
        return x
