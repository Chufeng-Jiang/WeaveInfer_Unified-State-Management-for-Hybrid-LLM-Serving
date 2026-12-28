"""Trace-calibrated online step-cost estimates. One profile per engine, never shared across models."""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from pathlib import Path
from statistics import median
from typing import NamedTuple

import torch

from flexengine.engine.config import use_grouped_prefill
from flexengine.engine.scheduler.cost_operators import OperatorModel, Terms


class CostEstimate(NamedTuple):
    p50_ms: float
    p95_ms: float
    confidence: float


def _summarize(values) -> CostEstimate:
    """Summarize the ratios of actual to prior latency for a single bucket."""
    ordered = sorted(values)
    n = len(ordered)
    center = median(ordered)
    tail = ordered[math.ceil(0.95 * n) - 1]
    deviation = median(abs(v - center) for v in ordered)
    # Before 20 observations the empirical P95 is the maximum. Limit the
    # leverage of a single stall, without clipping repeated slow executions.
    if 3 <= n < 20:
        tail = min(tail, max(ordered[-2], center + max(center / 2, 6 * deviation)))
    # After a sustained drop in service time the rolling maximum can stay
    # elevated for dozens of steps. Preserve the median and the recent jitter.
    if n >= 6:
        recent = list(values)[-5:]
        level = median(recent)
        jitter = median(abs(v - level) for v in recent)
        tail = min(tail, max(center, level + max(0.04 * level, 3 * jitter)))
    # Support and relative dispersion, not a probability of meeting a deadline.
    confidence = n / (n + 8) * center / (center + deviation)
    return CostEstimate(center, tail, confidence)


def _batch_bin(n):
    # Keep small decode batches distinct and bound the number of large bins.
    return n if n <= 8 else 5 + n.bit_length()


def _execution_path(config):
    path = {
        name: getattr(config, name, False)
        for name in ("cuda_graph", "batched_decode", "hybrid_kernels", "selective_lm_head", "packed_prefill")
    }
    if path["packed_prefill"]:
        path["packed_numerics"] = getattr(config, "packed_numerics", "auto")
    return path


class ArchitectureCost:
    def __init__(self, adapter, kv_per_token: int, state_bytes: int):
        self.family = getattr(adapter.config, "model_type", "unknown")
        self.hidden_size = getattr(adapter.config, "hidden_size", None)
        self.kv_per_token = kv_per_token
        self.state_bytes = state_bytes
        self.operators = OperatorModel(adapter)
        self.weights = self.operators.weights
        self.linear_layers = self.operators.linear_layers
        self.device = getattr(adapter, "device", None)
        activation = "mamba_hidden_act" if self.family == "nemotron_h" else "hidden_act"
        self.silu = getattr(adapter.config, activation, "silu") in ("silu", "swish")
        self.execution_path = self.microbench = self.last_step = None
        self.hardware = {}
        self.bandwidth = 300e6  # bytes/ms
        self.compute = 50e9  # FLOP/ms
        device = self.device
        if device is not None and torch.device(device).type == "cuda":
            props = torch.cuda.get_device_properties(device)
            self.hardware = {
                "gpu": props.name,
                "gpu_total_bytes": props.total_memory,
                "gpu_capability": [props.major, props.minor],
                "gpu_sm_count": props.multi_processor_count,
            }
            # Conservative startup estimates, replaced by data as bins fill.
            # CUDA reports kHz (cycles/ms) and the full memory bus width in bits.
            clock = getattr(props, "memory_clock_rate", 0)
            bus = getattr(props, "memory_bus_width", 0)
            if clock > 0 and bus > 0:
                self.bandwidth = 0.5 * 2 * clock * bus / 8
            if getattr(props, "clock_rate", 0) > 0:
                self.compute = props.clock_rate * props.multi_processor_count * 256
        self.samples = defaultdict(lambda: deque(maxlen=64))
        self._summaries = {}
        self._nearest = {}
        self._warmed = set()
        self.warmup_observations = self.offline_warmup = 0
        self.last_warmup = False
        self._misses = 0
        self._absolute_error_ms = 0.0
        self._p95_absolute_error_ms = 0.0
        self._residuals = defaultdict(lambda: deque(maxlen=32))
        self._margins = {}
        self._anchors = {}
        self.errors = deque(maxlen=100)
        self.bad_windows = 0
        self.fallback = False
        self.observations = 0
        self.offline_samples = 0
        self.save_ms = self.restore_ms = 0.01 + state_bytes / self.bandwidth

    def configure(self, config):
        """Configure the execution path before collecting or loading samples."""
        if self.observations or self.offline_samples:
            raise RuntimeError("Cannot change an active cost profile")
        path = _execution_path(config)
        if self.execution_path is not None and self.execution_path != path:
            raise RuntimeError("Cannot change execution path in an existing cost profile")
        if getattr(config, "cost_microbench", False) and self.microbench is None:
            from flexengine.engine.scheduler.cost_operators import measure_cuda

            self.microbench = measure_cuda(self.device, config.dtype)
            self.bandwidth = self.microbench["bytes_per_ms"]
            self.compute = self.microbench["flops_per_ms"]
            self.save_ms = self.restore_ms = 0.01 + self.state_bytes / self.bandwidth
        self.execution_path = path
        packed = path["batched_decode"] and config.attention_backend == "triton" and bool(self.hardware)
        direct = packed and path["hybrid_kernels"] and config.hybrid_state_backend == "pool" and self.silu
        # Qwen has a native batched fallback with a separate gather/scatter.
        # OLMo and Nemotron only batch cached rows with the slot kernels.
        self.operators.direct_slots = direct and self.family in ("qwen3_5_text", "olmo_hybrid", "nemotron_h")
        self.operators.batch_linear = self.operators.direct_slots or (packed and self.family == "qwen3_5_text")
        packed_prefill = direct and self.family == "qwen3_5_text" and path["packed_prefill"]
        self.operators.grouped_prefill = packed_prefill and use_grouped_prefill(path["packed_numerics"], self.hidden_size)
        self.operators.packed_prefill = packed_prefill and not self.operators.grouped_prefill

    def components(self, prefill: int, decode: int = 0, context: int = 0, sequences: int = 1) -> Terms:
        return self.operators.components(
            prefill, decode, context, sequences, self.kv_per_token, self.state_bytes, self.bandwidth, self.compute
        )

    def _prior(self, prefill: int, decode: int, context: int, sequences: int) -> float:
        return sum(self.components(prefill, decode, context, sequences))

    @staticmethod
    def _key(prefill, decode, context, sequences):
        # Split mixed batches by both decode count and prefill sequence count.
        # The prior accounts for absolute KV traffic, bins model context effects.
        mean_context = context // max(sequences, 1)
        return (
            bool(prefill),
            bool(decode),
            prefill.bit_length(),
            _batch_bin(decode),
            _batch_bin(max(sequences - decode, 0)),
            (mean_context // 128).bit_length(),
        )

    def estimate(self, prefill: int, decode: int = 0, context: int = 0, sequences: int = 1) -> CostEstimate:
        key = self._key(prefill, decode, context, sequences)
        scale = self._prior(prefill, decode, context, sequences)
        distance = 0
        if key not in self.samples:
            # Borrow only from the nearest batch of the same operation kind.
            if key not in self._nearest:
                candidates = (
                    (sum(abs(a - b) for a, b in zip(key[2:], k[2:])), k) for k in self.samples if key[:2] == k[:2]
                )
                self._nearest[key] = min(candidates, default=None)
            match = self._nearest[key]
            if match is None:
                # Hybrid layers run per sequence. Until a mixed step has
                # completed, use the two measured components as a rough bound.
                if self.linear_layers and prefill and decode:
                    fill = self.estimate(prefill, 0, 0, max(1, sequences - decode))
                    gen = self.estimate(0, decode, context, decode)
                    if fill.confidence and gen.confidence:
                        return CostEstimate(scale, max(scale, fill.p95_ms + gen.p95_ms), 0.0)
                return CostEstimate(scale, scale, 0.0)
            distance, key = match
            if self.linear_layers:
                # A roofline ratio alone over-extrapolates changes in chunk
                # length and misses per-sequence work. Temper it geometrically
                # and count one shared batch overhead alongside private state.
                prior, batch = self._anchors[key]
                growth = (1 + sequences) / (1 + batch)
                adjustment = (prior / scale) ** 0.75 * (math.sqrt(growth) if prefill else growth)
                scale *= min(2.0, max(0.5, adjustment))
        if key not in self._summaries:
            self._summaries[key] = _summarize(self.samples[key])
        center, tail, confidence = self._summaries[key]
        if distance or len(self.samples[key]) < 3:
            tail *= 1 + self._margins.get(key[:2], 0.0)
        return CostEstimate(scale * center, scale * tail, confidence / (1 + distance))

    def predict(self, prefill: int, decode: int = 0, context: int = 0, sequences: int = 1) -> float:
        return self.estimate(prefill, decode, context, sequences).p95_ms

    def _record(self, buckets, anchors, prefill, decode, context, sequences, actual_ms, prior=None):
        key = self._key(prefill, decode, context, sequences)
        if prior is None:
            prior = self._prior(prefill, decode, context, sequences)
        buckets[key].append(actual_ms / prior)
        anchors[key] = (prior, sequences)
        return key

    def _layout(self):
        return {
            "family": self.family,
            "kv_bytes_per_token": self.kv_per_token,
            "state_bytes_per_request": self.state_bytes,
        }

    def _check_metadata(self, metadata, config) -> str:
        if (
            not isinstance(metadata, dict)
            or not isinstance(metadata.get("config"), dict)
            or not metadata["config"]
        ):
            raise ValueError("Calibration requires run_metadata.json with an engine config")
        previous = metadata["config"]
        for field in (
            "model",
            "model_revision",
            "dtype",
            "attention_backend",
            "rmsnorm_backend",
            "hybrid_state_backend",
            "kv_block_size",
        ):
            expected = getattr(config, field)
            if previous.get(field) != expected or metadata.get(field, expected) != expected:
                raise ValueError(f"Incompatible calibration trace: {field}")
        # Older engines lacked the new switches and always used the original
        # paths. A trace without them is safe only with those paths disabled.
        expected_path = _execution_path(config)
        if self.execution_path is not None and self.execution_path != expected_path:
            raise ValueError("Incompatible calibration execution path")
        for field, expected in expected_path.items():
            if field == "packed_numerics":
                if previous.get(field, "fast") != expected or metadata.get(field, expected) != expected:
                    raise ValueError(f"Incompatible calibration trace: {field}")
            elif previous.get(field, False) is not expected or metadata.get(field, expected) is not expected:
                raise ValueError(f"Incompatible calibration trace: {field}")
        device = str(config.device).partition(":")[0]
        for recorded in (previous.get("device"), metadata.get("configured_device", previous.get("device"))):
            if str(recorded).partition(":")[0] != device:
                raise ValueError("Incompatible calibration trace: device type")
        if device == "cuda":
            if not self.hardware:
                raise ValueError("Cannot validate calibration GPU without a CUDA adapter")
            for field, value in self.hardware.items():
                # Older metadata provided only the GPU model and memory size.
                required = field in ("gpu", "gpu_total_bytes")
                if (required or field in metadata) and metadata.get(field) != value:
                    raise ValueError(f"Incompatible calibration trace: {field}")
        elif self.hardware:
            raise ValueError("Incompatible calibration trace: device type")
        return device

    def calibrate(self, trace_directory: str | Path, config) -> int:
        """Seed the rolling bins from a prior engine trace without advancing online error windows."""
        if not trace_directory:
            return 0
        root = Path(trace_directory)
        metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf8"))
        device = self._check_metadata(metadata, config)
        execution_path = _execution_path(config)

        # Validate the whole trace before committing any samples. A late mismatch
        # can occur if a trace directory was reused for another model.
        staged = defaultdict(self.samples.default_factory)
        anchors = {}
        layout = self._layout()
        warmed = set()
        count = warmup = 0
        with (root / "steps.jsonl").open(encoding="utf8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                step = json.loads(line)
                if not isinstance(step, dict) or not step:
                    raise ValueError(f"Invalid calibration step at steps.jsonl:{number}")
                if "context_tokens" not in step:
                    continue  # Older traces lack the KV-read feature needed for normalization.
                recorded = step.get("cost_model")
                if not isinstance(recorded, dict) or any(recorded.get(k) != v for k, v in layout.items()):
                    raise ValueError(f"Incompatible calibration layout at steps.jsonl:{number}")
                if recorded.get("execution_path") is not None:
                    recorded_path = {"packed_prefill": False, **recorded["execution_path"]}
                    if recorded_path["packed_prefill"]:
                        recorded_path.setdefault("packed_numerics", "fast")
                    if recorded_path != execution_path:
                        raise ValueError(f"Incompatible execution path at steps.jsonl:{number}")
                if any(recorded.get(k, v) != v for k, v in self.hardware.items()):
                    raise ValueError(f"Incompatible calibration GPU at steps.jsonl:{number}")
                if step.get("attention", config.attention_backend) != config.attention_backend:
                    raise ValueError(f"Incompatible attention backend at steps.jsonl:{number}")
                features = tuple(
                    step.get(k) for k in ("prefill_tokens", "decode_tokens", "context_tokens", "batch_size")
                )
                if any(type(n) is not int or n < 0 for n in features):
                    raise ValueError(f"Invalid token counts at steps.jsonl:{number}")
                prefill, decode, _, batch = features
                if not batch or not decode <= batch <= prefill + decode:
                    raise ValueError(f"Invalid batch size at steps.jsonl:{number}")
                ms = step.get("gpu_ms") if device == "cuda" else None
                if ms is None:
                    ms = step.get("model_ms", step.get("executor_wall_ms"))
                if type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0:
                    raise ValueError(f"Invalid execution time at steps.jsonl:{number}")
                kind = (bool(prefill), bool(decode))
                # Read the explicit marker when available. Infer first executions
                # for v1 traces, independent of the current engine's warmup.
                cold = recorded.get("last_warmup", kind not in warmed)
                warmed.add(kind)
                if cold or step.get("warmup", False):
                    warmup += 1
                    continue
                self._record(staged, anchors, *features, ms)
                count += 1
        if not count:
            raise ValueError("Calibration trace contains no steady steps with context_tokens")
        for key, values in staged.items():
            self.samples[key].extend(values)
            self._summaries.pop(key, None)
        self._nearest.clear()
        self._anchors.update(anchors)
        self.offline_warmup += warmup
        self.offline_samples += count
        return count

    def observe(self, prefill, decode, context, sequences, actual_ms):
        if not math.isfinite(actual_ms) or actual_ms <= 0:
            return
        self.observations += 1
        kind = (bool(prefill), bool(decode))
        self.last_warmup = kind not in self._warmed
        estimate = self.estimate(prefill, decode, context, sequences)
        terms = self.components(prefill, decode, context, sequences)
        prior = sum(terms)
        # Use the prediction made BEFORE this observation. Evidence comes
        # from the whole batch. Do not pretend the terms are timed kernels.
        self.last_step = {
            "operation": "mixed" if prefill and decode else "decode" if decode else "prefill",
            "prior_terms_ms": terms._asdict(),
            "prior_ms": prior,
            "p50_ms": estimate.p50_ms,
            "p95_ms": estimate.p95_ms,
            "p50_factor": estimate.p50_ms / prior,
            "observed_factor": None if self.last_warmup else actual_ms / prior,
            "actual_ms": actual_ms,
        }
        if self.last_warmup:
            self._warmed.add(kind)
            self.warmup_observations += 1
            return
        bins = len(self.samples)
        key = self._record(self.samples, self._anchors, prefill, decode, context, sequences, actual_ms, prior)
        if len(self.samples) != bins:
            self._nearest.clear()
        self._summaries.pop(key, None)
        # Normalizing and rescaling identical timings can differ by an ulp.
        missed = actual_ms > estimate.p95_ms * (1 + 1e-12)
        self._absolute_error_ms += abs(actual_ms - estimate.p50_ms)
        self._p95_absolute_error_ms += abs(actual_ms - estimate.p95_ms)
        # Update only after scoring this batch. Borrow a bounded jitter
        # margin for sparse bins from earlier predictions of the same kind.
        residuals = self._residuals[kind]
        residuals.append(actual_ms / estimate.p95_ms)
        if len(residuals) >= 8:
            center = median(residuals)
            spread = median(abs(r - center) for r in residuals)
            self._margins[kind] = min(0.10, 3 * spread)
        self._misses += missed
        self.errors.append(missed)
        if len(self.errors) == 100:
            self.bad_windows = self.bad_windows + 1 if sum(self.errors) > 15 else 0
            self.fallback = self.bad_windows >= 2
            self.errors.clear()

    def replay_ms(self, tokens: int, chunk: int) -> float:
        full, tail = divmod(tokens, chunk)
        return full * self.predict(chunk) + (self.predict(tail) if tail else 0.0)

    def stats(self):
        steady = self.observations - self.warmup_observations
        return {
            **self._layout(),
            **self.hardware,
            "version": 2,
            "operator_bytes": self.operators.sizes.copy(),
            "execution_path": self.execution_path,
            "microbench": self.microbench,
            "last_step": self.last_step,
            "warmup_observations": self.warmup_observations,
            "last_warmup": self.last_warmup,
            "offline_warmup": self.offline_warmup,
            "steady_observations": steady,
            "p50_mae_ms": self._absolute_error_ms / steady if steady else None,
            "p95_mae_ms": self._p95_absolute_error_ms / steady if steady else None,
            "p95_sparse_margin": {
                name: self._margins.get(kind, 0.0)
                for name, kind in (("prefill", (True, False)), ("decode", (False, True)), ("mixed", (True, True)))
            },
            "p95_miss_rate": self._misses / steady if steady else None,
            "bad_windows": self.bad_windows,
            "observations": self.observations,
            "offline_samples": self.offline_samples,
            "bins": len(self.samples),
            "fallback": self.fallback,
            "save_ms": self.save_ms,
            "restore_ms": self.restore_ms,
        }
