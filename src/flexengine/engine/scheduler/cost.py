"""Trace-calibrated online step-cost estimates. One profile per engine, never shared across models."""

from __future__ import annotations

import json
import math
from collections import defaultdict, deque
from pathlib import Path


class ArchitectureCost:
    def __init__(self, adapter, kv_per_token: int, state_bytes: int):
        self.family = getattr(adapter.config, "model_type", "unknown")
        self.kv_per_token = kv_per_token
        self.state_bytes = state_bytes
        # Cold-start priors only. Use parameter bytes read once per batch,
        # KV reads for decode, and recurrent read/write traffic per sequence.
        self.weights = sum(t.nbytes for t in adapter.model.parameters())
        self.linear_layers = sum(
            k in ("linear_attention", "mamba") for k in getattr(adapter.config, "layer_types", ()) or ()
        )
        self.samples = defaultdict(lambda: deque(maxlen=64))
        self.errors = deque(maxlen=100)
        self.bad_windows = 0
        self.fallback = False
        self.observations = 0
        self.offline_samples = 0
        self.save_ms = self.restore_ms = 0.01 + state_bytes / 300e6

    def _prior(self, prefill: int, decode: int, context: int, sequences: int) -> float:
        # Conservative start at 300 GB/s, 50 TFLOP/s, 2 bytes per parameter.
        memory = (self.weights + self.kv_per_token * context + 2 * self.state_bytes * sequences) / 300e6
        compute = self.weights * (prefill + decode) / 50e9
        return 0.05 + max(memory, compute) + self.linear_layers * sequences * 0.025

    @staticmethod
    def _key(prefill, decode, sequences):
        return (bool(prefill), bool(decode), prefill.bit_length(), sequences.bit_length())

    def predict(self, prefill: int, decode: int = 0, context: int = 0, sequences: int = 1) -> float:
        values = self.samples.get(self._key(prefill, decode, sequences))
        scale = self._prior(prefill, decode, context, sequences)
        if values:
            return scale * sorted(values)[math.ceil(0.95 * len(values)) - 1]
        # Unseen chunk sizes inherit calibration for similar operations.
        relatives = [
            v for k, bucket in self.samples.items() if k[:2] == (bool(prefill), bool(decode)) for v in bucket
        ]
        return scale * (sorted(relatives)[len(relatives) // 2] if relatives else 1.0)

    def _record(self, buckets, prefill, decode, context, sequences, actual_ms):
        key = self._key(prefill, decode, sequences)
        buckets[key].append(actual_ms / self._prior(prefill, decode, context, sequences))

    def _layout(self):
        return {
            "family": self.family,
            "kv_bytes_per_token": self.kv_per_token,
            "state_bytes_per_request": self.state_bytes,
        }

    @staticmethod
    def _check_metadata(metadata, config) -> str:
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
            "cuda_graph",
            "kv_block_size",
        ):
            expected = getattr(config, field)
            if previous.get(field) != expected or metadata.get(field, expected) != expected:
                raise ValueError(f"Incompatible calibration trace: {field}")
        device = str(config.device).partition(":")[0]
        for recorded in (previous.get("device"), metadata.get("configured_device", previous.get("device"))):
            if str(recorded).partition(":")[0] != device:
                raise ValueError("Incompatible calibration trace: device type")
        return device

    def calibrate(self, trace_directory: str | Path, config) -> int:
        """Seed the rolling bins from a prior engine trace without advancing online error windows."""
        if not trace_directory:
            return 0
        root = Path(trace_directory)
        metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf8"))
        device = self._check_metadata(metadata, config)

        # Validate the whole trace before committing any samples. A late mismatch
        # can occur if a trace directory was reused for another model.
        staged = defaultdict(self.samples.default_factory)
        layout = self._layout()
        count = 0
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
                    ms = step.get("executor_wall_ms")
                if type(ms) not in (float, int) or not math.isfinite(ms) or ms <= 0:
                    raise ValueError(f"Invalid execution time at steps.jsonl:{number}")
                self._record(staged, *features, ms)
                count += 1
        if not count:
            raise ValueError("Calibration trace contains no steps with context_tokens")
        for key, values in staged.items():
            self.samples[key].extend(values)
        self.offline_samples += count
        return count

    def observe(self, prefill, decode, context, sequences, actual_ms):
        predicted = self.predict(prefill, decode, context, sequences)
        self._record(self.samples, prefill, decode, context, sequences, actual_ms)
        self.observations += 1
        self.errors.append(actual_ms > predicted)
        if len(self.errors) == 100:
            self.bad_windows = self.bad_windows + 1 if sum(self.errors) > 15 else 0
            self.fallback = self.bad_windows >= 2
            self.errors.clear()

    def replay_ms(self, tokens: int, chunk: int) -> float:
        full, tail = divmod(tokens, chunk)
        return full * self.predict(chunk) + (self.predict(tail) if tail else 0.0)

    def stats(self):
        return {
            **self._layout(),
            "observations": self.observations,
            "offline_samples": self.offline_samples,
            "bins": len(self.samples),
            "fallback": self.fallback,
            "save_ms": self.save_ms,
            "restore_ms": self.restore_ms,
        }
