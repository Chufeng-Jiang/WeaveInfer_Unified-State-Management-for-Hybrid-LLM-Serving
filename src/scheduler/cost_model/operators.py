"""Analytical operator costs and optional CUDA calibration for the step planner.

Times describe estimates, not directly timed kernels. A step's measured latency
calibrates the sum, so overlap between operators is not charged twice.
"""

from __future__ import annotations

import math
from statistics import median
from typing import NamedTuple

import torch


class Terms(NamedTuple):
    attention: float
    linear: float
    mlp: float
    state: float
    overhead: float


def _group(name, kinds):
    path = name.split(".")
    if "linear_attn" in path or "mamba" in path:
        return "linear"
    if "self_attn" in path or "attention" in path:
        return "attention"
    if "mlp" in path:
        return "mlp"
    # Nemotron-H names attention, MLP and Mamba-2 blocks alike.
    if "mixer" in path and "layers" in path:
        index = path[path.index("layers") + 1]
        if index.isdigit() and int(index) < len(kinds):
            return {
                "full_attention": "attention",
                "linear_attention": "linear",
                "mamba": "linear",
                "mlp": "mlp",
            }.get(kinds[int(index)], "overhead")
    return "overhead"


class OperatorModel:
    """Count unique parameter bytes once, retaining no references to the model."""

    def __init__(self, adapter):
        cfg = adapter.config
        kinds = getattr(cfg, "layer_types", ()) or ()
        model = adapter.model
        self.sizes = dict.fromkeys(("attention", "linear", "mlp", "overhead"), 0)
        params = (
            model.named_parameters()
            if hasattr(model, "named_parameters")
            else (("", p) for p in model.parameters())
        )
        # BF16/FP16 matmuls cost two FLOPs per two-byte weight and token.
        self.flops = self.sizes.copy()
        for name, param in params:
            group = _group(name, kinds)
            self.sizes[group] += param.nbytes
            self.flops[group] += 2 * param.numel() if hasattr(param, "numel") else param.nbytes
        self.weights = sum(self.sizes.values())
        self.classified = self.weights > self.sizes["overhead"]
        self.linear_layers = sum(k in ("linear_attention", "mamba") for k in kinds)
        layers = getattr(adapter, "layers", None) or sum(k == "full_attention" for k in kinds)
        nq = getattr(cfg, "num_attention_heads", 0) or 0
        dim = getattr(cfg, "head_dim", 0) or getattr(cfg, "hidden_size", 0) // max(nq, 1)
        # QK^T and PV both cost two FLOPs per channel per query-key pair.
        self.pair_flops = 4 * layers * nq * dim
        self.batch_linear = self.direct_slots = self.packed_prefill = self.grouped_prefill = False

    def components(self, prefill, decode, context, sequences, kv_bytes, state_bytes, bandwidth, compute) -> Terms:
        tokens = prefill + decode
        kv = kv_bytes * context / bandwidth
        state = 2 * state_bytes * sequences / bandwidth
        linear = self.linear_layers * sequences * 0.025
        if not self.classified:
            # Metadata-only adapters may have no layer names. Preserve the
            # aggregate roofline instead of inventing operator weight shares.
            other = max(self.weights / bandwidth, self.weights * tokens / compute - kv - state)
            return Terms(kv, linear, 0.0, state, 0.05 + other)
        if self.grouped_prefill and prefill:
            # Native chunk solves keep the sequence dimension private and
            # gather/scatter a layer of state for each prefill row.
            state += 4 * state_bytes * max(0, sequences - decode) / bandwidth
        if self.packed_prefill and prefill:
            # The packed path reads every private state but shares mixer
            # launches and projections, including the leading decode rows.
            linear = self.linear_layers * 0.025
        elif self.batch_linear and decode > 1:
            # The cached rows share one mixer launch. The old gather/scatter
            # path reads and writes every state twice in addition to the update.
            linear = self.linear_layers * (sequences - decode + 1) * 0.025
            if not self.direct_slots:
                state += 4 * state_bytes * decode / bandwidth
        # Token counts are aggregate. Approximate context by its average
        # per sequence and include within-chunk causal prefill work.
        pairs = tokens * context / max(sequences, 1)
        pairs += prefill * (1 + prefill / max(sequences - decode, 1)) * 0.5
        attention = max(kv, self.pair_flops * pairs / compute)
        sizes, flops = self.sizes, self.flops
        return Terms(
            attention + max(sizes["attention"] / bandwidth, flops["attention"] * tokens / compute),
            linear + max(sizes["linear"] / bandwidth, flops["linear"] * tokens / compute),
            max(sizes["mlp"] / bandwidth, flops["mlp"] * tokens / compute),
            state,
            # Includes norms, embeddings, output head and fixed dispatch.
            0.05 + max(sizes["overhead"] / bandwidth, flops["overhead"] * sequences / compute),
        )


def _elapsed(op, repetitions):
    for _ in range(3):
        op()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repetitions):
        start.record()
        op()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    ms = median(samples)
    if not math.isfinite(ms) or ms <= 0:
        raise RuntimeError("Invalid GPU microbenchmark timing")
    return ms


@torch.inference_mode()
def measure_cuda(device, dtype: str, repetitions: int = 7):
    """Measure effective D2D and GEMM rates once before the first step.

    Preallocate the outputs and avoid touching the request RNG or state pool.
    The copy counts both the source read and destination write.
    """
    if torch.device(device).type != "cuda":
        raise ValueError("cost_microbench requires a CUDA device")
    precision = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype not in precision or repetitions < 1:
        raise ValueError("Invalid microbenchmark dtype or repetition count")
    size = 128 * 2**20
    dim = 2048
    with torch.cuda.device(device):
        src = torch.ones(size, device=device, dtype=torch.uint8)
        dst = torch.empty_like(src)
        copy_ms = _elapsed(lambda a=src, b=dst: b.copy_(a), repetitions)
        del src, dst
        a = torch.full((dim, dim), 0.01, device=device, dtype=precision[dtype])
        b = torch.ones_like(a)
        c = torch.empty_like(a)
        mm_ms = _elapsed(lambda: torch.mm(a, b, out=c), repetitions)
    return {
        "dtype": dtype,
        "repetitions": repetitions,
        "copy_bytes": size,
        "copy_ms": copy_ms,
        "gemm_dim": dim,
        "gemm_ms": mm_ms,
        "bytes_per_ms": 2 * size / copy_ms,
        "flops_per_ms": 2 * dim**3 / mm_ms,
    }
