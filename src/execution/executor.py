"""Run reserved batches via CUDA Graph or eager execution, without publishing tokens."""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from weaveinfer.execution.graphs.cuda_graph import DecodeGraphManager
from weaveinfer.execution.sampling.sampler import batched_greedy
from weaveinfer.execution.state import BatchExecution
from weaveinfer.observability.traces import nvtx


def sampling_rows(chunks, running):
    """Use final *reserved* lengths. Replayed states must never resample a token."""
    rows = []
    for i, chunk in enumerate(chunks):
        req = running[chunk.request_id]
        end = req.cached_tokens + len(chunk.input_ids)
        if not req.replaying and end >= len(req.prompt_ids) + max(0, len(req.generated_ids) - 1):
            rows.append(i)
    return tuple(rows) if len(rows) != len(chunks) else None


@dataclass(slots=True)
class ExecutionResult:
    outputs: list[torch.Tensor | None]
    greedy: dict[int, int]
    started: float
    model_ms: float
    gpu_ms: float | None
    graph_before: dict | None
    kernels: int | None
    launches: int | None


class ModelExecutor:
    def __init__(self, adapter, config, cache, execution):
        self.adapter, self.config = adapter, config
        self.cache, self.execution = cache, execution
        hybrid = getattr(adapter, "hybrid", False)
        self.hybrid = hybrid
        dtype = cache.dtype
        self.graph_manager = None
        self.graph_scratch_blocks: list[int] = []
        if hybrid and config.cuda_graph:
            from weaveinfer.execution.graphs.hybrid_graph import HybridGraphs

            self.graph_manager = HybridGraphs(adapter, self.cache, config, execution)
            if execution.capabilities.grouped_prefill and dtype == torch.bfloat16:
                from weaveinfer.execution.graphs.chunk_graph import ChunkGraph

                for length in (64, 128):
                    if length <= min(
                        config.prefill_chunk_size, config.max_model_len, config.max_num_batched_tokens
                    ):
                        execution.chunk_graphs[length] = ChunkGraph(self.cache.state_pool, length)
        elif config.cuda_graph and self.cache.device.type == "cuda" and hasattr(adapter, "decode_static"):
            self.graph_manager = DecodeGraphManager(self.cache.device)
            scratch_id = "__weaveinfer_graph_scratch__"
            self.cache.reserve(scratch_id, max(self.graph_manager.buckets) * config.kv_block_size)
            self.graph_scratch_blocks = list(self.cache.tables[scratch_id])

    def _graph_inputs(self, chunks, batch_size: int) -> dict[str, torch.Tensor]:
        max_blocks = (self.config.max_model_len + self.config.kv_block_size - 1) // self.config.kv_block_size
        ids = torch.zeros(batch_size, dtype=torch.long, device=self.cache.device)
        positions = torch.zeros(batch_size, dtype=torch.long, device=self.cache.device)
        tables = torch.empty((batch_size, max_blocks), dtype=torch.long, device=self.cache.device)
        for row in range(batch_size):
            scratch = self.graph_scratch_blocks[row]
            tables[row].fill_(scratch)
        for row, chunk in enumerate(chunks):
            ids[row] = chunk.input_ids[0]
            positions[row] = chunk.start
            table = self.cache.tables[chunk.request_id]
            tables[row, : len(table)] = torch.tensor(table, dtype=torch.long, device=self.cache.device)
        return {"input_ids": ids, "positions": positions, "block_tables": tables}

    def _graph_forward(self, chunks, running) -> list[torch.Tensor] | None:
        if self.graph_manager is None or not all(len(chunk.input_ids) == 1 for chunk in chunks):
            return None
        for chunk in chunks:
            req = running[chunk.request_id]
            if not req.generated_ids or req.replaying or req.in_prefill:
                return None
        if self.hybrid:
            return self.graph_manager.forward(chunks)
        active = len(chunks)
        bucket = self.graph_manager.bucket_for(active)
        if bucket is None:
            self.graph_manager.record_fallback()
            return None
        try:
            if not self.graph_manager.has_capture(bucket):
                examples = self._graph_inputs(chunks, bucket)
                self.graph_manager.capture(
                    bucket,
                    lambda input_ids, positions, block_tables, active_mask: self.adapter.decode_static(
                        input_ids, positions, block_tables, active_mask, self.cache
                    ),
                    examples,
                )
            output = self.graph_manager.replay(active, self._graph_inputs(chunks, active))
            return [output[row] for row in range(active)]
        except (RuntimeError, ValueError):
            self.graph_manager.record_fallback()
            return None

    def execute(self, planned, running, new_tokens: int) -> ExecutionResult:
        cuda_start = cuda_end = None
        if self.cache.device.type == "cuda":
            cuda_start, cuda_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            cuda_start.record()
        graph_before = self.graph_manager.stats() if self.graph_manager is not None else None
        executor_start = time.perf_counter()
        scheduled_at = time.monotonic()
        for chunk in planned:
            req = running[chunk.request_id]
            if req.first_scheduled_at is None:
                req.first_scheduled_at = scheduled_at
        profiler = (
            torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ]
            )
            if self.config.profile_kernels
            else nullcontext()
        )
        with profiler as trace, nvtx(f"executor/step batch={len(planned)} tokens={new_tokens}"):
            ready = None  # Graph replays contain only active decoders.
            outputs = self._graph_forward(planned, running)
            if outputs is None:
                if self.config.selective_lm_head or (cuda_end is not None and len(planned) > 1):
                    ready = sampling_rows(planned, running)
                batch = BatchExecution(self.execution, ready if self.config.selective_lm_head else None)
                outputs = self.adapter.forward(planned, self.cache, batch)
        kernels = launches = None
        if trace is not None:
            events = trace.events()
            kernels = sum(
                event.device_type == torch.autograd.DeviceType.CUDA
                and not event.name.lower().startswith(("memcpy", "memset"))
                for event in events
            )
            launches = sum(
                event.name.startswith(("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch"))
                for event in events
            )
        if len(outputs) != len(planned):
            raise RuntimeError("wrong executor output count")
        greedy = {}
        if cuda_end is not None:
            cuda_end.record()
            if len(planned) > 1:
                # Queue the reduction before waiting on the host. Keep it
                # outside the model timer and leave per-request RNG alone.
                rows = range(len(planned)) if ready is None else ready
                greedy = batched_greedy(
                    outputs, (i for i in rows if running[planned[i].request_id].temperature == 0.0)
                )
            cuda_end.synchronize()
        gpu_ms = cuda_start.elapsed_time(cuda_end) if cuda_end is not None else None
        actual_ms = gpu_ms if gpu_ms is not None else (time.perf_counter() - executor_start) * 1000
        return ExecutionResult(outputs, greedy, executor_start, actual_ms, gpu_ms, graph_before, kernels, launches)
