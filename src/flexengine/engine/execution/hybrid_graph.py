"""Decode-only graph support for pooled hybrid models. The caller serializes pool access."""
from __future__ import annotations

import torch

from flexengine.engine.execution.cuda_graph import DecodeGraphManager
from flexengine.inference.models.linear_state import gather_linear_states


class HybridGraphs(DecodeGraphManager):
    def __init__(self, adapter, cache, config):
        # Round the largest supported active count up to its replay bucket.
        limit = min(config.hybrid_state_slots or config.max_num_seqs, config.max_num_seqs, 16)
        buckets = tuple(b for b in (1, 2, 4, 8, 16) if b // 2 < limit)
        super().__init__(cache.device, buckets)
        self.adapter = adapter
        self.cache = cache
        self.width = (config.max_model_len + config.kv_block_size - 1) // config.kv_block_size
        self._prepare()

    @torch.inference_mode()
    def _prepare(self):
        # Warmup and capture must not advance a live recurrence. Every row is
        # inactive, including row zero, which may later own a private KV page.
        from flexengine.inference.models.qwen2 import QwenAdapter

        fast_qwen = (type(self.adapter) is QwenAdapter and self.adapter.config.model_type == "qwen3_5_text"
                     and self.adapter.model.model.norm.weight.dtype == torch.bfloat16)

        def run(**inputs):
            if fast_qwen:
                inputs["graph_optimized"] = True
            return self.adapter.decode_slots(**inputs, cache=self.cache)

        for size in self.buckets:
            sample = {
                key: torch.zeros(shape, device=self.device, dtype=torch.long)
                for key, shape in (("input_ids", (size,)), ("positions", (size,)),
                                   ("slot_ids", (size,)), ("block_tables", (size, self.width)))
            }
            self.capture(size, run, sample, inactive=True, pack_long=True)

    def forward(self, chunks):
        count = len(chunks)
        bucket = self.bucket_for(count)
        if bucket is None:
            self.record_fallback()
            return None
        cache = self.cache
        states = gather_linear_states(self.adapter.config, chunks, cache)
        slots = [s.slot.id for s in states]
        if len(set(slots)) != count:
            raise ValueError("duplicate graph decode slot")
        tables = []
        page_size = cache.layout.block_size
        for c, state in zip(chunks, states, strict=True):
            table = cache.tables[c.request_id]
            if (c.start < 1 or len(c.input_ids) != 1 or not state.has_previous_state()
                    or c.start // page_size >= len(table) or len(table) > self.width
                    or cache.refs[table[c.start // page_size]] != 1):
                raise ValueError("invalid hybrid graph decode row")
            tables.extend(table)
            tables.extend([0] * (self.width - len(table)))
        # Match the four static views in _prepare, followed by the mask.
        # Copy from pinned storage instead of issuing per-field memset/copy
        # pairs and synchronizing on a temporary device tensor.
        padding = bucket - count
        zeros = [0] * padding
        fields = ([c.input_ids[0] for c in chunks] + zeros + [c.start for c in chunks] + zeros + slots + zeros
                  + tables + [0] * (self.width * padding) + [1] * count + zeros)
        host = torch.tensor(fields, dtype=torch.long, device="cpu", pin_memory=True)
        captured = self._graphs[bucket]
        captured.staging.copy_(host, non_blocking=True)
        # After replay is submitted the private states may already have changed.
        # Never retry an eager forward on top of partially advanced states.
        output = self._launch(captured, count)
        cache.hybrid_kernel_steps += 1
        cache.batched_decode_steps += int(count > 1)
        cache.projected_rows += count
        return list(output.unbind())
