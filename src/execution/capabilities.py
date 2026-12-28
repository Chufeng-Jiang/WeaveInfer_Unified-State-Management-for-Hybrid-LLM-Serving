"""Static execution features, conservative scheduler assumptions and per-batch checks."""

from __future__ import annotations

from dataclasses import dataclass

from weaveinfer.core.config import use_grouped_prefill

QWEN_HYBRID = "qwen3_5_text"
SLOT_FAMILIES = frozenset((QWEN_HYBRID, "olmo_hybrid", "nemotron_h"))
PACKED_CONTEXT_LIMIT = 2048
PACKED_TOKEN_LIMIT = 4096
_PACKED_DIMS = (16, 32, 64, 128)


def supports_slot_activation(activation: str) -> bool:
    return activation in ("silu", "swish")


@dataclass(frozen=True, slots=True)
class ExecutionCapabilities:
    """Features enabled for one configured adapter, before looking at any requests."""

    batched_decode: bool = True
    hybrid_kernels: bool = False
    direct_slots: bool = False
    batch_linear: bool = False
    packed_prefill: bool = False
    grouped_prefill: bool = False

    @classmethod
    def resolve(
        cls, config, model_config, *, cuda: bool, hybrid: bool | None = None, adapter_backend: str | None = None
    ):
        family = getattr(model_config, "model_type", "unknown")
        # Offline cost analysis can build an adapter from model metadata alone.
        if hybrid is None:
            hybrid = family in SLOT_FAMILIES
        qwen = hybrid and family == QWEN_HYBRID
        # An injected adapter can use a different backend than the engine requested.
        triton = config.attention_backend == "triton" and adapter_backend in (None, "triton")
        batched = hybrid and cuda and config.batched_decode and triton
        kernels = batched and config.hybrid_kernels and config.hybrid_state_backend == "pool"
        activation = "mamba_hidden_act" if family == "nemotron_h" else "hidden_act"
        compatible = supports_slot_activation(getattr(model_config, activation, "silu"))
        direct = kernels and family in SLOT_FAMILIES and compatible
        packed = (
            qwen
            and direct
            and config.packed_prefill
            and getattr(model_config, "linear_key_head_dim", None) in _PACKED_DIMS
            and getattr(model_config, "linear_value_head_dim", None) in _PACKED_DIMS
        )
        grouped = packed and use_grouped_prefill(
            config.packed_numerics, getattr(model_config, "hidden_size", None)
        )
        return cls(
            batched_decode=config.batched_decode,
            hybrid_kernels=kernels,
            direct_slots=direct,
            # Qwen has a native batched gather/scatter fallback without slot kernels.
            batch_linear=direct or (qwen and batched),
            packed_prefill=packed,
            grouped_prefill=grouped,
        )


def packed_plan(features: ExecutionCapabilities, family: str, max_model_len: int) -> tuple[bool, bool]:
    """Reserve the packed scheduling margin only if the full context fits.

    A longer service context can still contain batches eligible for packed execution.
    """
    packed = (
        family == QWEN_HYBRID
        and max_model_len <= PACKED_CONTEXT_LIMIT
        and features.packed_prefill
    )
    return packed, packed and features.grouped_prefill


def can_pack_batch(features: ExecutionCapabilities, chunks, lengths) -> bool:
    """Check the actual positions and row order *after* reservations and truncation."""
    if not features.packed_prefill or not features.direct_slots:
        return False
    if not lengths or max(lengths) <= 1 or sum(lengths) > PACKED_TOKEN_LIMIT:
        return False
    seen_prefill = False
    for chunk, size in zip(chunks, lengths, strict=True):
        if chunk.start + size > PACKED_CONTEXT_LIMIT:
            return False
        # Grouped arithmetic preserves native one-token recurrence. Only a prefix
        # of initialized singletons can precede the multi-token rows.
        if features.grouped_prefill and size == 1 and (seen_prefill or not chunk.start):
            return False
        seen_prefill |= size > 1
    return True
