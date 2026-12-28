"""Translate completed execution and scheduler observations into a stable JSONL record."""

from __future__ import annotations

import time

import torch


def step_record(config, batch, result, *, step, started, scheduler_ms, executor_wall_ms, graph_delta, estimate):
    planned = batch.chunks
    prefill_ids = batch.prefill_ids
    prefill_tokens, decode_tokens, context, count = batch.features
    return {
        "predicted_ms": estimate.p95_ms,
        "predicted_p50_ms": estimate.p50_ms,
        "prediction_confidence": estimate.confidence,
        "prefill_chunks": [len(c.input_ids) for c in planned if c.request_id in prefill_ids],
        "step": step,
        "batch_size": count,
        "request_ids": [c.request_id for c in planned],
        "context_tokens": context,
        "kernel_launch_count": result.kernels,
        "launch_api_calls": result.launches,
        "new_tokens": prefill_tokens + decode_tokens,
        "prefill_tokens": prefill_tokens,
        "decode_tokens": decode_tokens,
        "wall_ms": (time.perf_counter() - started) * 1000.0,
        "scheduler_ms": scheduler_ms,
        "executor_wall_ms": executor_wall_ms,
        "model_ms": result.model_ms,
        "gpu_ms": result.gpu_ms,
        "policy": config.scheduler_policy,
        "attention": config.attention_backend,
        "cuda_allocated_bytes": torch.cuda.memory_allocated() if result.gpu_ms is not None else None,
        "cuda_reserved_bytes": torch.cuda.memory_reserved() if result.gpu_ms is not None else None,
        "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated() if result.gpu_ms is not None else None,
        "cuda_graph_delta": graph_delta,
    }
