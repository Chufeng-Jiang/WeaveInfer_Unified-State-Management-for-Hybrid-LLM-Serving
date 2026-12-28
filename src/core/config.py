"""Configuration and environment parsing for the single-GPU engine."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

from weaveinfer.models.revisions import MODEL_REVISIONS


def matched_kv_blocks(base_blocks: int, base_block_size: int, candidate_block_size: int) -> int:
    if min(base_blocks, base_block_size, candidate_block_size) <= 0:
        raise ValueError("KV block counts and sizes must be positive")
    total_tokens = base_blocks * base_block_size
    if total_tokens % candidate_block_size:
        raise ValueError("candidate block size must divide total KV token capacity")
    return total_tokens // candidate_block_size


POLICIES = ("fcfs", "decode_first", "slo_aware", "adaptive", "state_aware", "memory_aware", "auto")


def use_grouped_prefill(mode: str, hidden_size: int | None) -> bool:
    """The pinned Qwen3.5-4B text decoder has width 2560."""
    return mode == "grouped" or (mode == "auto" and hidden_size == 2560)


@dataclass(frozen=True)
class EngineConfig:
    model: str = "Qwen/Qwen3-4B"
    model_revision: str = ""  # optional immutable HF commit SHA
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_model_len: int = 2048
    max_num_seqs: int = 8
    max_num_batched_tokens: int = 128
    prefill_chunk_size: int = 128
    max_waiting: int = 64
    kv_block_size: int = 16
    kv_num_blocks: int = 1024
    prefix_cache: bool = False
    prefix_cache_max_entries: int = 128
    cost_profile: str = ""  # optional compatible engine trace directory
    hybrid_state_backend: str = "pool"
    hybrid_state_slots: int = 0  # 0 follows max_num_seqs
    hybrid_cache_budget_mib: int = 0  # 0 disables the explicit KV + linear storage limit
    checkpoint_policy: str = "adaptive"  # enabled by prefix_cache on hybrid models
    checkpoint_slots: int = 4
    checkpoint_interval: int = 128
    cold_slots: int = 0  # CPU-backed linear snapshots, with GPU-resident KV pages
    cold_dtype: str = "fp32"
    cold_prefetch: bool = True
    cuda_graph: bool = False
    batched_decode: bool = True
    cost_microbench: bool = False
    profile_kernels: bool = False
    hybrid_kernels: bool = False
    packed_prefill: bool = False
    packed_numerics: str = "auto"
    selective_lm_head: bool = True
    scheduler_policy: str = "fcfs"
    policy_window: int = 8
    policy_min_dwell: int = 4
    attention_backend: str = "blockwise"  # blockwise, materialized, triton, flashinfer
    rmsnorm_backend: str = "torch"  # torch, triton
    ttft_slo_ms: float = 2000.0
    itl_slo_ms: float = 200.0
    idle_sleep_seconds: float = 0.003
    trace_dir: str = ""
    trace_steps: bool = True
    max_output_tokens: int = 512
    random_seed: int = 42

    def __post_init__(self) -> None:
        for name in (
            "max_model_len",
            "max_num_seqs",
            "max_num_batched_tokens",
            "prefill_chunk_size",
            "kv_block_size",
            "kv_num_blocks",
            "prefix_cache_max_entries",
            "max_output_tokens",
            "policy_window",
            "policy_min_dwell",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.hybrid_state_backend not in ("reference", "pool"):
            raise ValueError("Unknown hybrid state backend")
        if self.checkpoint_policy not in ("fixed", "adaptive"):
            raise ValueError("Unknown checkpoint policy")
        if min(self.hybrid_state_slots, self.hybrid_cache_budget_mib) < 0:
            raise ValueError("Hybrid capacity and budget must be nonnegative")
        if min(self.checkpoint_interval, self.checkpoint_slots) <= 0:
            raise ValueError("Checkpoint interval and slots must be positive")
        if self.cold_slots < 0 or self.cold_dtype not in ("fp32", "bf16", "int8"):
            raise ValueError("invalid cold checkpoint capacity or format")
        if self.cold_slots and (not self.prefix_cache or self.hybrid_state_backend != "pool"):
            raise ValueError("cold checkpoints require prefix caching and the hybrid state pool")
        if self.max_waiting < 0:
            raise ValueError("max_waiting must be nonnegative")
        if not all(math.isfinite(v) and v > 0 for v in (self.itl_slo_ms, self.ttft_slo_ms)):
            raise ValueError("SLO durations must be finite and positive")
        if self.packed_numerics not in ("auto", "grouped", "fast"):
            raise ValueError("Unknown packed_numerics")
        if self.scheduler_policy not in POLICIES:
            raise ValueError("Unknown scheduler_policy")
        if self.attention_backend not in ("blockwise", "materialized", "triton", "flashinfer"):
            raise ValueError("Unknown attention_backend")
        if self.rmsnorm_backend not in ("torch", "triton"):
            raise ValueError("Unknown rmsnorm_backend")
        if self.kv_num_blocks * self.kv_block_size < self.max_model_len:
            raise ValueError("KV pool cannot contain one max-length request")
        if self.max_num_batched_tokens < 1:
            raise ValueError("token budget must be positive")

    @classmethod
    def from_env(cls) -> EngineConfig:
        def env(key: str, cast, default):
            value = os.getenv(f"WEAVEINFER_{key.upper()}")
            return cast(value) if value is not None else default

        defaults = cls()
        kwargs = {}
        for key, field_type in (
            ("model", str),
            ("model_revision", str),
            ("device", str),
            ("dtype", str),
            ("max_model_len", int),
            ("max_num_seqs", int),
            ("max_num_batched_tokens", int),
            ("prefill_chunk_size", int),
            ("max_waiting", int),
            ("kv_block_size", int),
            ("kv_num_blocks", int),
            ("scheduler_policy", str),
            ("prefix_cache_max_entries", int),
            ("policy_window", int),
            ("policy_min_dwell", int),
            ("cost_profile", str),
            ("hybrid_state_backend", str),
            ("hybrid_state_slots", int),
            ("hybrid_cache_budget_mib", int),
            ("checkpoint_policy", str),
            ("checkpoint_slots", int),
            ("checkpoint_interval", int),
            ("cold_slots", int),
            ("cold_dtype", str),
            ("packed_numerics", str),
            ("attention_backend", str),
            ("rmsnorm_backend", str),
            ("ttft_slo_ms", float),
            ("itl_slo_ms", float),
            ("idle_sleep_seconds", float),
            ("trace_dir", str),
            ("max_output_tokens", int),
            ("random_seed", int),
        ):
            kwargs[key] = env(key, field_type, getattr(defaults, key))
        if not kwargs["model_revision"]:
            kwargs["model_revision"] = MODEL_REVISIONS.get(kwargs["model"], "")
        kwargs["trace_steps"] = env("trace_steps", lambda v: v.lower() in ("true", "yes", "1"), True)
        kwargs["prefix_cache"] = env("prefix_cache", lambda v: v.lower() in ("true", "yes", "1"), False)
        kwargs["cuda_graph"] = env("cuda_graph", lambda v: v.lower() in ("true", "yes", "1"), False)
        kwargs["batched_decode"] = env("batched_decode", lambda v: v.lower() in ("true", "yes", "1"), True)
        kwargs["cost_microbench"] = env("cost_microbench", lambda v: v.lower() in ("true", "yes", "1"), False)
        for key in ("hybrid_kernels", "packed_prefill", "selective_lm_head", "cold_prefetch", "profile_kernels"):
            kwargs[key] = env(key, lambda v: v.lower() in ("true", "yes", "1"), getattr(defaults, key))
        return cls(**kwargs)
