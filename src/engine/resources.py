"""Set up model-dependent storage once before admission begins."""

from __future__ import annotations

import torch

from flexengine.memory.allocator import CacheLayout, PagedKVCache
from flexengine.memory.checkpoints import Checkpoints
from flexengine.memory.hybrid import HybridStateManager
from flexengine.memory.prefix import PrefixCache
from flexengine.memory.state_pool import StateLayout
from flexengine.scheduler.cost_model.model import ArchitectureCost


class EngineResources:
    def __init__(self, config, adapter, execution):
        hybrid = getattr(adapter, "hybrid", False)
        if config.profile_kernels and torch.device(adapter.device).type != "cuda":
            raise ValueError("profiling kernels requires CUDA")
        if config.cold_slots and not hybrid:
            raise ValueError("cold checkpoints require a hybrid model")
        features = execution.capabilities
        if hybrid and config.cuda_graph and not (features.direct_slots and hasattr(adapter, "decode_slots")):
            raise ValueError(
                "Hybrid graph requires a supported pooled adapter with CUDA, Triton and --hybrid-kernels"
            )
        dtype = next(adapter.model.parameters()).dtype
        kv_bytes = 2 * adapter.layers * adapter.nkv * adapter.dim * dtype.itemsize
        state_bytes = StateLayout.from_config(adapter.config).bytes_per_slot(dtype) if hybrid else 0
        capacity = config.hybrid_state_slots or config.max_num_seqs
        snapshots = config.checkpoint_slots if config.prefix_cache and hybrid else 0
        total_bytes = kv_bytes * config.kv_num_blocks * config.kv_block_size + state_bytes * (capacity + snapshots)
        if hybrid and config.hybrid_cache_budget_mib and total_bytes > config.hybrid_cache_budget_mib * 2**20:
            raise ValueError(f"KV and linear state require {total_bytes} bytes, exceeding hybrid cache budget")
        self.cache = PagedKVCache(
            CacheLayout(
                layers=adapter.layers,
                num_blocks=config.kv_num_blocks,
                block_size=config.kv_block_size,
                kv_heads=adapter.nkv,
                head_dim=adapter.dim,
            ),
            device=adapter.device,
            dtype=dtype,
        )
        self.cost = ArchitectureCost(adapter, kv_bytes, state_bytes)
        self.cost.configure(config, capabilities=execution.capabilities)
        if config.cost_profile:
            self.cost.calibrate(config.cost_profile, config)
        self.hybrid_state = None
        self.checkpoints = None
        self.prefix_cache = None
        if hybrid:
            self.hybrid_state = HybridStateManager(
                self.cache,
                adapter.config,
                capacity=capacity,
                backend=config.hybrid_state_backend,
                snapshot_capacity=snapshots,
            )
            if self.hybrid_state.pool is not None:
                self.hybrid_state.pool.fast_copy = features.hybrid_kernels
            if snapshots:
                if config.cold_slots and config.hybrid_cache_budget_mib:
                    from flexengine.memory.cold import ColdStore

                    total_bytes += ColdStore.staging_size(
                        self.hybrid_state.pool, config.cold_slots, config.cold_dtype
                    )
                    if total_bytes > config.hybrid_cache_budget_mib * 2**20:
                        raise ValueError("cold staging exceeds hybrid cache budget")
                self.hybrid_state.pool.warmup_copy()
                self.checkpoints = Checkpoints(self.hybrid_state, self.cost, config)
        elif config.prefix_cache:
            self.prefix_cache = PrefixCache(self.cache, config.prefix_cache_max_entries)
        self.prefix_index = self.checkpoints or self.prefix_cache
