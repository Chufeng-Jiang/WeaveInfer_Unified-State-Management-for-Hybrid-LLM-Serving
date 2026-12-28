"""Thread-owned, single-GPU inference runtime.

The worker serializes GPU execution. HTTP clients interact with thread-safe
per-request event queues; each scheduling iteration runs multiple requests.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict, deque
from contextlib import nullcontext

import torch

from flexengine.engine.config import EngineConfig, use_grouped_prefill
from flexengine.engine.execution.cuda_graph import DecodeGraphManager
from flexengine.engine.kv_cache.allocator import CacheExhausted, CacheLayout, PagedKVCache
from flexengine.engine.kv_cache.checkpoints import Checkpoints
from flexengine.engine.kv_cache.hybrid import HybridStateManager, StateExhausted
from flexengine.engine.kv_cache.prefix import PrefixCache
from flexengine.engine.kv_cache.state_pool import StateLayout
from flexengine.engine.sampling.sampler import batched_greedy, sample
from flexengine.engine.scheduler.cost import ArchitectureCost
from flexengine.engine.scheduler.policies import Chunk, Scheduler
from flexengine.engine.scheduler.state import TERMINAL, Event, Request, State
from flexengine.engine.scheduler.state_aware import StateAwareScheduler
from flexengine.operations.observability.metrics import RuntimeMetrics
from flexengine.operations.observability.traces import TraceWriter, nvtx


class BusyError(RuntimeError):
    pass


def sampling_rows(chunks, running):
    """Use final *reserved* lengths. Replayed states must never resample a token."""
    rows = []
    for i, chunk in enumerate(chunks):
        req = running[chunk.request_id]
        end = req.cached_tokens + len(chunk.input_ids)
        if not req.replaying and end >= len(req.prompt_ids) + max(0, len(req.generated_ids) - 1):
            rows.append(i)
    return tuple(rows) if len(rows) != len(chunks) else None


class Engine:
    def __init__(self, config: EngineConfig, adapter):
        self.config = config
        self.adapter = adapter
        hybrid = getattr(adapter, "hybrid", False)
        if config.profile_kernels and torch.device(adapter.device).type != "cuda":
            raise ValueError("profiling kernels requires CUDA")
        if config.cold_slots and not hybrid:
            raise ValueError("cold checkpoints require a hybrid model")
        use_slots = (hybrid and config.hybrid_kernels and config.batched_decode
                     and config.hybrid_state_backend == "pool" and config.attention_backend == "triton"
                     and torch.device(adapter.device).type == "cuda")
        if hybrid and config.cuda_graph and not (use_slots and hasattr(adapter, "decode_slots")):
            raise ValueError("Hybrid graph requires a supported pooled adapter with CUDA, Triton and --hybrid-kernels")
        self.tokenizer = adapter.tokenizer
        if self.tokenizer is None:
            raise ValueError("adapter.tokenizer required")
        dtype = next(adapter.model.parameters()).dtype
        kv_bytes = 2 * adapter.layers * adapter.nkv * adapter.dim * dtype.itemsize
        state_bytes = StateLayout.from_config(adapter.config).bytes_per_slot(dtype) if hybrid else 0
        capacity = config.hybrid_state_slots or config.max_num_seqs
        snapshots = config.checkpoint_slots if config.prefix_cache and hybrid else 0
        total_bytes = kv_bytes * config.kv_num_blocks * config.kv_block_size + state_bytes * (capacity + snapshots)
        if hybrid and config.hybrid_cache_budget_mib and total_bytes > config.hybrid_cache_budget_mib * 2**20:
            raise ValueError(f"KV and linear state require {total_bytes} bytes, exceeding hybrid cache budget")
        self.cache = PagedKVCache(CacheLayout(
            layers=adapter.layers, num_blocks=config.kv_num_blocks,
            block_size=config.kv_block_size, kv_heads=adapter.nkv, head_dim=adapter.dim,
        ), device=adapter.device, dtype=dtype)
        self.cache.batched_decode = config.batched_decode
        self.cache.hybrid_kernels = use_slots
        cfg = adapter.config
        self.cache.packed_prefill = bool(
            config.packed_prefill and use_slots and getattr(cfg, "model_type", "") == "qwen3_5_text"
            and cfg.linear_key_head_dim in (16, 32, 64, 128) and cfg.linear_value_head_dim in (16, 32, 64, 128)
            and getattr(cfg, "hidden_act", "silu") in ("swish", "silu")
        )
        self.cache.grouped_prefill = self.cache.packed_prefill and use_grouped_prefill(
            config.packed_numerics, getattr(cfg, "hidden_size", None)
        )
        self.cost = ArchitectureCost(adapter, kv_bytes, state_bytes)
        self.cost.configure(config)
        if config.cost_profile:
            self.cost.calibrate(config.cost_profile, config)
        self.hybrid_state = None
        self.checkpoints = None
        self.prefix_cache = None
        if hybrid:
            self.hybrid_state = HybridStateManager(
                self.cache, adapter.config, capacity=capacity, backend=config.hybrid_state_backend,
                snapshot_capacity=snapshots,
            )
            if self.hybrid_state.pool is not None:
                self.hybrid_state.pool.fast_copy = use_slots
            if snapshots:
                if config.cold_slots and config.hybrid_cache_budget_mib:
                    from flexengine.engine.kv_cache.cold import ColdStore

                    total_bytes += ColdStore.staging_size(self.hybrid_state.pool, config.cold_slots, config.cold_dtype)
                    if total_bytes > config.hybrid_cache_budget_mib * 2**20:
                        raise ValueError("cold staging exceeds hybrid cache budget")
                self.hybrid_state.pool.warmup_copy()
                self.checkpoints = Checkpoints(self.hybrid_state, self.cost, config)
        elif config.prefix_cache:
            self.prefix_cache = PrefixCache(self.cache, config.prefix_cache_max_entries)
        self.prefix_index = self.checkpoints or self.prefix_cache
        self.prefix_saved_tokens = 0
        self.graph_manager = None
        self.graph_scratch_blocks: list[int] = []
        if hybrid and config.cuda_graph:
            from flexengine.engine.execution.hybrid_graph import HybridGraphs
            self.graph_manager = HybridGraphs(adapter, self.cache, config)
            if self.cache.grouped_prefill and dtype == torch.bfloat16:
                from flexengine.engine.execution.chunk_graph import ChunkGraph

                for length in (64, 128):
                    if length <= min(config.prefill_chunk_size, config.max_model_len, config.max_num_batched_tokens):
                        self.cache.chunk_graphs[length] = ChunkGraph(self.cache.state_pool, length)
        elif config.cuda_graph and self.cache.device.type == "cuda" and hasattr(adapter, "decode_static"):
            self.graph_manager = DecodeGraphManager(self.cache.device)
            scratch_id = "__flex_graph_scratch__"
            self.cache.reserve(scratch_id, max(self.graph_manager.buckets) * config.kv_block_size)
            self.graph_scratch_blocks = list(self.cache.tables[scratch_id])
        if config.scheduler_policy in ("state_aware", "memory_aware", "auto"):
            self.scheduler = StateAwareScheduler(config, self.cost, self.cache, self.checkpoints)
        else:
            self.scheduler = Scheduler(
                config.scheduler_policy, config.max_num_batched_tokens,
                config.ttft_slo_ms, config.itl_slo_ms, config.prefill_chunk_size,
            )
        self.waiting: deque[Request] = deque()
        self.running: OrderedDict[str, Request] = OrderedDict()
        self.all_requests: dict[str, Request] = {}
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.worker: threading.Thread | None = None
        self.fault: str | None = None
        self.step_index = 0
        self.request_sequence = 0
        self.completed_count = 0
        self.cancelled_count = 0
        self.trace = TraceWriter(config.trace_dir)
        self.trace.metadata(config)
        self.metrics = RuntimeMetrics()
        self._update_metrics()
        eos = adapter.config.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, (list, tuple, set)) else ({eos} if eos is not None else set())

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.shutdown.clear()
        self.worker = threading.Thread(target=self._worker, name="flexengine-cuda-worker", daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.shutdown.set()
        if self.worker:
            self.worker.join(timeout=20)
        with self.lock:
            for req in list(self.all_requests.values()):
                if req.state not in TERMINAL:
                    self._finish(req, State.CANCELLED, "cancelled")

            if self.checkpoints:
                self.checkpoints.clear()
            self._update_metrics()

    def _update_metrics(self):
        shared = self.prefix_index.shared_blocks if self.prefix_index else 0
        self.metrics.update_gauges(len(self.waiting), len(self.running), self.cache.used_blocks, shared)
        if self.hybrid_state:
            self.metrics.update_state(self.hybrid_state.stats())

    def submit(self, prompt: str, max_tokens: int = 128, temperature: float = 0.0, top_k: int = 0,
               priority: int = 0, seed: int | None = None) -> Request:
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must be a non-empty string")
        if not (1 <= max_tokens <= self.config.max_output_tokens):
            raise ValueError(f"max_tokens must be between 1 and {self.config.max_output_tokens}")
        if not (0.0 <= temperature <= 5.0) or top_k < 0:
            raise ValueError("invalid sampling parameters")
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not ids:
            bos = getattr(self.tokenizer, "bos_token_id", None)
            if bos is None:
                raise ValueError("empty encoded prompt")
            ids = [bos]
        if len(ids) + max_tokens > self.config.max_model_len:
            raise ValueError(f"prompt tokens ({len(ids)}) + max_tokens ({max_tokens}) exceeds max_model_len ({self.config.max_model_len})")
        if self.graph_scratch_blocks:
            # Graph padding uses pinned pages that no request can reclaim.
            usable = (self.config.kv_num_blocks - len(self.graph_scratch_blocks)) * self.config.kv_block_size
            # The final sampled token is never written to the cache.
            if len(ids) + max_tokens - 1 > usable:
                raise ValueError(f"request exceeds KV capacity after CUDA Graph reservation ({usable})")
        with self.lock:
            if self.shutdown.is_set() or self.fault:
                raise BusyError("engine is not accepting requests")
            if len(self.waiting) >= self.config.max_waiting:
                raise BusyError("bounded waiting queue is full")
            request_id = "cmpl-" + uuid.uuid4().hex
            req = Request(request_id, ids, max_tokens, temperature, top_k, priority)
            req.rng = torch.Generator(device="cpu")
            # The same trace + request order is reproducible across policies.
            # An explicit seed can override order for a specific request.
            req.rng.manual_seed(seed if seed is not None else (self.config.random_seed + self.request_sequence))
            self.request_sequence += 1
            self.waiting.append(req)
            self.all_requests[request_id] = req
            if self.metrics.registry is not None:
                self.metrics.requests.inc()
            return req

    def cancel(self, request_id: str) -> bool:
        with self.lock:
            req = self.all_requests.get(request_id)
            if req is None or req.state in TERMINAL:
                return False
            req.cancelled_requested = True
            # Worker lock protects entire forward. If in flight, cancellation
            # takes effect at the next safe boundary.
            self._finish(req, State.CANCELLED, "cancelled")
            self._update_metrics()
            return True

    def _finish(self, req: Request, state: State, reason: str, error: str | None = None) -> None:
        if req.state in TERMINAL:
            return
        req.transition(state)
        req.finished_at = time.monotonic()
        req.finish_reason = reason
        req.error = error
        self._release(req.request_id)
        self.running.pop(req.request_id, None)
        self.waiting = deque(r for r in self.waiting if r.request_id != req.request_id)
        if not self.waiting and self.checkpoints and self.checkpoints.predictions:
            self.checkpoints.prefetch(())
        if state is State.FAILED:
            req.events.put(Event("error", error=error or reason, finish_reason=reason))
        else:
            # Emit remaining stable text on the terminal event, if needed.
            remaining = req.text[len(req.emitted_text):] if req.text.startswith(req.emitted_text) else ""
            if remaining:
                req.emitted_text += remaining
                req.events.put(Event("token", text=remaining))
            req.events.put(Event("done", finish_reason=reason))
        self.trace.write("requests", req.snapshot())
        self.all_requests.pop(req.request_id, None)
        self.completed_count += 1
        self.cancelled_count += int(state is State.CANCELLED)
        if self.metrics.registry is not None:
            self.metrics.completed.labels(reason=reason).inc()
            self.metrics.e2e.observe(req.finished_at - req.arrived)
            if req.first_token_at:
                self.metrics.ttft.observe(req.first_token_at - req.arrived)

    def _admit(self) -> None:
        limit = self.config.max_num_seqs
        if self.hybrid_state:
            limit = min(limit, self.hybrid_state.capacity)
        while self.waiting and len(self.running) < limit:
            if isinstance(self.scheduler, StateAwareScheduler):
                # Replaying a just-evicted sequence on a full cache can cause
                # two long prefills to evict each other without ever decoding.
                req = self.scheduler.next_admission(self.waiting, self.running.values())
                if req is None:
                    break
                self.waiting.remove(req)
            else:
                req = self.waiting.popleft()
            if req.state in TERMINAL:
                continue
            if self.checkpoints:
                restored = self.checkpoints.restore(req)
                if restored:
                    req.cached_tokens = restored
                    req.effective_reused_tokens = max(req.effective_reused_tokens, restored)
                    req.record_recovery()
                    req.prefix_cache_hit = True
                    req.saved_prefill_tokens += restored
                    self.prefix_saved_tokens += restored
                    if self.metrics.registry is not None:
                        self.metrics.prefix_hits.inc()
                        self.metrics.prefix_saved.inc(restored)
                self.checkpoints.notice(req)
            if self.prefix_cache is not None and req.request_id not in self.cache.tables:
                match = self.prefix_cache.lookup(req.prompt_ids, self._prefix_identity())
                if match is not None:
                    self.cache.attach_prefix(req.request_id, match.block_ids)
                    req.cached_tokens = match.cached_tokens
                    req.effective_reused_tokens = max(req.effective_reused_tokens, req.cached_tokens)
                    req.record_recovery()
                    req.prefix_cache_hit = True
                    req.saved_prefill_tokens += match.cached_tokens
                    self.prefix_saved_tokens += match.cached_tokens
                    if self.metrics.registry is not None:
                        self.metrics.prefix_hits.inc()
                        self.metrics.prefix_saved.inc(match.cached_tokens)
            if isinstance(self.scheduler, StateAwareScheduler):
                self.scheduler.record_admission(req.cached_tokens > 0)
            req.transition(State.RUNNING)
            self.running[req.request_id] = req

    def _prefix_identity(self) -> tuple:
        layout = self.cache.layout
        return (
            self.config.model, self.config.model_revision, layout.layers, layout.kv_heads,
            layout.head_dim, layout.block_size, str(self.cache.dtype),
        )

    def _maybe_insert_prefix(self, req: Request) -> None:
        if self.checkpoints:
            # Only prompt boundaries can become checkpoints. Skip the
            # batch-wide deadline scan for every subsequent decode token.
            if req.cached_tokens > len(req.prompt_ids):
                return
            deadline = min(((r.last_token_at + self.config.itl_slo_ms / 1000)
                            for r in self.running.values() if r.last_token_at is not None),
                           default=float("inf"))
            before = self.checkpoints.evictions
            self.checkpoints.capture(req, (deadline - time.monotonic()) * 1000)
            if self.metrics.registry is not None:
                self.metrics.prefix_evictions.inc(self.checkpoints.evictions - before)
            return
        if self.prefix_cache is None or req.prefix_inserted:
            return
        complete_tokens = len(req.prompt_ids) // self.cache.layout.block_size * self.cache.layout.block_size
        if complete_tokens == 0 or req.cached_tokens < complete_tokens:
            return
        evictions_before = self.prefix_cache.evictions
        self.prefix_cache.insert(req.request_id, req.prompt_ids, self._prefix_identity())
        req.prefix_inserted = True
        evicted = self.prefix_cache.evictions - evictions_before
        if evicted and self.metrics.registry is not None:
            self.metrics.prefix_evictions.inc(evicted)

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
            tables[row, :len(table)] = torch.tensor(table, dtype=torch.long, device=self.cache.device)
        return {"input_ids": ids, "positions": positions, "block_tables": tables}

    def _graph_forward(self, chunks) -> list[torch.Tensor] | None:
        if self.graph_manager is None or not all(len(chunk.input_ids) == 1 for chunk in chunks):
            return None
        for chunk in chunks:
            req = self.running[chunk.request_id]
            if not req.generated_ids or req.replaying or req.in_prefill:
                return None
        if self.hybrid_state is not None:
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

    def _release(self, key):
        if self.hybrid_state:
            if key in self.cache.recurrent:
                self.hybrid_state.release(key)
        else:
            self.cache.free_request(key)

    def _reserve_kv(self, request_id: str, target: int):
        if self.prefix_index is not None:
            needed = self.cache.missing_blocks(request_id, target)
            if needed > self.cache.free_blocks:
                evicted = self.prefix_index.evict_for_capacity(needed)
                if evicted and self.metrics.registry is not None:
                    self.metrics.prefix_evictions.inc(evicted)
        if self.hybrid_state:
            return self.hybrid_state.try_reserve(request_id, target)
        self.cache.reserve(request_id, target)
        return None

    def _preempt(self, victim: Request) -> None:
        self._release(victim.request_id)
        victim.pending_recovery.append((victim.cached_tokens, time.monotonic()))
        victim.last_preempt_step = self.step_index
        victim.cached_tokens = 0
        victim.replaying = bool(victim.generated_ids)
        victim.preemptions += 1
        victim.transition(State.PREEMPTED)
        self.running.pop(victim.request_id, None)
        self.waiting.append(victim)
        if self.metrics.registry is not None:
            self.metrics.preemptions.inc()

    def _reserve_plan(self, proposed, leases):
        planned = []
        selected = set()
        for chunk in proposed:
            key = chunk.request_id
            req = self.running.get(key)
            if req is None:
                continue
            if self.checkpoints:
                limit = self.checkpoints.boundary(req, chunk.start, len(chunk.input_ids))
                chunk = Chunk(key, chunk.input_ids[:limit], chunk.start)
            target = chunk.start + len(chunk.input_ids)
            try:
                lease = self._reserve_kv(key, target)
            except StateExhausted:
                continue  # slot retirement is event-driven, evicting KV won't help
            except CacheExhausted:
                peers = [r for k, r in self.running.items()
                         if k != key and k not in selected and self.cache.tables.get(k)]
                if not peers:
                    continue
                if isinstance(self.scheduler, StateAwareScheduler) and not self.cost.fallback:
                    missing = self.cache.missing_blocks(key, target) - self.cache.free_blocks
                    victims = self.scheduler.victims(peers, missing, self.step_index)
                    # A group may jointly hold pages, with no individual owner.
                    # If nobody can run, drain the peers and let one request progress.
                    if not victims and not planned:
                        victims = peers
                else:
                    victims = [min(peers, key=lambda r: (r.priority, -r.cached_tokens))]
                if not victims:
                    continue
                # A shared page becomes reclaimable only after its last live
                # owner leaves. Do not readmit the first victim before the
                # blocked head has had a chance to make forward progress.
                for victim in victims:
                    self._preempt(victim)
                remaining = [r for r in peers if r.request_id in self.running]
                while True:
                    try:
                        lease = self._reserve_kv(key, target)
                    except StateExhausted:
                        break
                    except CacheExhausted:
                        if planned or not remaining:
                            break
                        victim = min(remaining, key=lambda r: (r.priority, -r.cached_tokens))
                        remaining.remove(victim)
                        self._preempt(victim)
                    else:
                        if lease is not None:
                            leases.append(lease)
                        planned.append(chunk)
                        selected.add(key)
                        break
                continue
            if lease is not None:
                leases.append(lease)
            planned.append(chunk)
            selected.add(key)
        return planned

    def _state_stats(self):
        return {
            "hybrid_state": self.hybrid_state.stats() if self.hybrid_state else None,
            "checkpoints": self.checkpoints.stats() if self.checkpoints else None,
            "cost_model": self.cost.stats(),
            "hybrid_kernel_steps": self.cache.hybrid_kernel_steps,
            "packed_prefill_steps": self.cache.packed_prefill_steps,
            "grouped_prefill_steps": self.cache.grouped_prefill_steps,
            "chunk_graph_replays": sum(g.replays for g in self.cache.chunk_graphs.values()),
            "projected_rows": self.cache.projected_rows,
            "skipped_rows": self.cache.skipped_rows,
            "batched_decode_steps": self.cache.batched_decode_steps,
            "mixed_decode_steps": self.cache.mixed_decode_steps,
            "scheduler": self.scheduler.stats() if isinstance(self.scheduler, StateAwareScheduler)
            else {"policy": self.config.scheduler_policy},
        }

    @torch.inference_mode()
    def step(self) -> bool:
        with self.lock:
            if self.fault or self.shutdown.is_set():
                return False
            leases = []
            planned = []
            launched = False
            publishing = False
            try:
                step_start = time.perf_counter()
                if not self.running and not self.waiting:
                    return False
                if isinstance(self.scheduler, StateAwareScheduler):
                    self.scheduler.begin_step(self.running.values(), self.waiting)
                self._admit()
                if self.checkpoints and self.checkpoints.cold:
                    # Copy queued candidates while this step executes on the compute stream.
                    self.checkpoints.prefetch(self.waiting)
                if not self.running:
                    return False
                with nvtx("sched/select"):
                    proposed = self.scheduler.plan(list(self.running.values()))
                with nvtx("kv/reserve"):
                    planned = self._reserve_plan(proposed, leases)
                if not planned:
                    return False
                new_tokens = sum(len(c.input_ids) for c in planned)
                prefill_ids = {c.request_id for c in planned if self.running[c.request_id].in_prefill}
                prefill_tokens = sum(len(c.input_ids) for c in planned if c.request_id in prefill_ids)
                features = (prefill_tokens, new_tokens - prefill_tokens, sum(c.start for c in planned), len(planned))
                estimate = self.cost.estimate(*features)
                scheduler_ms = (time.perf_counter() - step_start) * 1000.0
                cuda_start = cuda_end = None
                if self.cache.device.type == "cuda":
                    cuda_start, cuda_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    cuda_start.record()
                graph_before = self.graph_manager.stats() if self.graph_manager is not None else None
                executor_start = time.perf_counter()
                scheduled_at = time.monotonic()
                for chunk in planned:
                    req = self.running[chunk.request_id]
                    if req.first_scheduled_at is None:
                        req.first_scheduled_at = scheduled_at
                launched = True
                profiler = torch.profiler.profile(activities=[
                    torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA,
                ]) if self.config.profile_kernels else nullcontext()
                with profiler as trace, nvtx(f"executor/step batch={len(planned)} tokens={new_tokens}"):
                    ready = None  # Graph replays contain only active decoders.
                    outputs = self._graph_forward(planned)
                    if outputs is None:
                        if self.config.selective_lm_head or (cuda_end is not None and len(planned) > 1):
                            ready = sampling_rows(planned, self.running)
                        if self.config.selective_lm_head:
                            self.cache.sampling_rows = ready
                        try:
                            outputs = self.adapter.forward(planned, self.cache)
                        finally:
                            self.cache.sampling_rows = None
                kernels = launches = None
                if trace is not None:
                    events = trace.events()
                    kernels = sum(event.device_type == torch.autograd.DeviceType.CUDA
                                  and not event.name.lower().startswith(("memcpy", "memset")) for event in events)
                    launches = sum(event.name.startswith(("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch"))
                                   for event in events)
                if len(outputs) != len(planned):
                    raise RuntimeError("wrong executor output count")
                greedy = {}
                if cuda_end is not None:
                    cuda_end.record()
                    if len(planned) > 1:
                        # Queue the reduction before waiting on the host. Keep it
                        # outside the model timer and leave per-request RNG alone.
                        rows = range(len(planned)) if ready is None else ready
                        greedy = batched_greedy(outputs, (
                            i for i in rows if self.running[planned[i].request_id].temperature == 0.0
                        ))
                    cuda_end.synchronize()
                gpu_ms = cuda_start.elapsed_time(cuda_end) if cuda_end is not None else None
                actual_ms = gpu_ms if gpu_ms is not None else (time.perf_counter() - executor_start) * 1000
                self.cost.observe(*features, actual_ms)
                for lease in leases:
                    self.hybrid_state.commit(lease)
                publishing = True
                for index, (chunk, logits) in enumerate(zip(planned, outputs, strict=True)):
                    req = self.running[chunk.request_id]
                    if req.replaying:
                        req.replayed_tokens += len(chunk.input_ids)
                    req.cached_tokens += len(chunk.input_ids)
                    req.record_recovery()
                    self._maybe_insert_prefix(req)
                    # If this was recomputation of an already-emitted prefix,
                    # we MUST NOT generate another token from that same prefix.
                    if req.in_prefill:
                        continue
                    if req.replaying:
                        req.replaying = False
                        continue
                    if logits is None:
                        raise RuntimeError("missing sampling row")
                    tid = greedy.get(index)
                    if tid is None:
                        tid = sample(logits, req.temperature, req.top_k, req.rng)
                    req.generated_ids.append(tid)
                    now = time.monotonic()
                    if req.first_token_at is None:
                        req.first_token_at = now
                    req.last_token_at = now
                    req.token_times.append(now)
                    req.text = self.tokenizer.decode(req.generated_ids, skip_special_tokens=True,
                                                     clean_up_tokenization_spaces=False)
                    # Don't emit a temporary Unicode replacement character
                    # that may be completed by following byte-level tokens.
                    stable = req.text.rstrip("\ufffd")
                    delta = stable[len(req.emitted_text):] if stable.startswith(req.emitted_text) else ""
                    if delta:
                        req.emitted_text += delta
                        req.events.put(Event("token", text=delta, token_id=tid))
                    if self.metrics.registry is not None:
                        self.metrics.tokens.inc()
                    if tid in self.eos_ids:
                        self._finish(req, State.FINISHED, "stop")
                    elif len(req.generated_ids) >= req.max_tokens:
                        self._finish(req, State.FINISHED, "length")
            except Exception as ex:  # noqa: BLE001 - fail closed on worker errors
                for lease in reversed(leases):
                    self.hybrid_state.abort(lease, after_write=launched)
                # A failed in-place update cannot be reused. Only retry an OOM
                # before sampling or publishing any output, with a bounded replay.
                if (isinstance(ex, torch.OutOfMemoryError) and leases and not publishing and planned
                        and all(self.running[c.request_id].recovery_attempts == 0 for c in planned)):
                    for c in planned:
                        req = self.running[c.request_id]
                        req.recovery_attempts += 1
                        self._preempt(req)
                    return False
                self.fault = f"{type(ex).__name__}: {ex}"
                for req in list(self.all_requests.values()):
                    if req.state not in TERMINAL:
                        self._finish(req, State.FAILED, "error", self.fault)
                if self.checkpoints:
                    self.checkpoints.clear()
                return False
            finally:
                self._update_metrics()
            executor_wall_ms = (time.perf_counter() - executor_start) * 1000.0
            graph_delta = (
                self.graph_manager.stats_delta(graph_before)
                if self.graph_manager is not None and graph_before is not None else None
            )
            self.step_index += 1
            if self.config.trace_steps:
                self.trace.write("steps", {
                    **self._state_stats(), "predicted_ms": estimate.p95_ms,
                    "predicted_p50_ms": estimate.p50_ms, "prediction_confidence": estimate.confidence,
                    "prefill_chunks": [len(c.input_ids) for c in planned if c.request_id in prefill_ids],
                    "step": self.step_index, "batch_size": len(planned),
                    "request_ids": [c.request_id for c in planned],
                    "context_tokens": features[2], "kernel_launch_count": kernels, "launch_api_calls": launches,
                    "new_tokens": new_tokens, "prefill_tokens": prefill_tokens,
                    "decode_tokens": new_tokens - prefill_tokens, "kv_used_blocks": self.cache.used_blocks,
                    "waiting": len(self.waiting), "running": len(self.running),
                    "wall_ms": (time.perf_counter() - step_start) * 1000.0,
                    "scheduler_ms": scheduler_ms, "executor_wall_ms": executor_wall_ms,
                    "model_ms": actual_ms, "gpu_ms": gpu_ms,
                    "policy": self.config.scheduler_policy, "attention": self.config.attention_backend,
                    "cuda_allocated_bytes": torch.cuda.memory_allocated() if cuda_end is not None else None,
                    "cuda_reserved_bytes": torch.cuda.memory_reserved() if cuda_end is not None else None,
                    "cuda_max_allocated_bytes": torch.cuda.max_memory_allocated() if cuda_end is not None else None,
                    "prefix_cache_hits": self.prefix_index.hits if self.prefix_index is not None else 0,
                    "prefix_saved_tokens": self.prefix_saved_tokens,
                    "prefix_evictions": self.prefix_index.evictions if self.prefix_index is not None else 0,
                    "prefix_shared_blocks": self.prefix_index.shared_blocks if self.prefix_index is not None else 0,
                    "prefix_cache": self.prefix_index.stats() if self.prefix_index is not None else None,
                    "cuda_graph": self.graph_manager.stats() if self.graph_manager is not None else None,
                    "cuda_graph_delta": graph_delta,
                })
            return True

    def _worker(self):
        while not self.shutdown.is_set() and not self.fault:
            work = self.step()
            if not work:
                time.sleep(self.config.idle_sleep_seconds)

    def snapshot(self):
        with self.lock:
            prefix = self.prefix_index
            graph = self.graph_manager.stats() if self.graph_manager is not None else None
            return {**self._state_stats(), "waiting": len(self.waiting), "running": len(self.running),
                    "cache_used_blocks": self.cache.used_blocks, "cache_free_blocks": self.cache.free_blocks,
                    "steps": self.step_index, "fault": self.fault,
                    "requests_total": self.request_sequence, "requests_completed": self.completed_count,
                    "requests_cancelled": self.cancelled_count,
                    "prefix_cache_hits": prefix.hits if prefix is not None else 0,
                    "prefix_saved_tokens": self.prefix_saved_tokens,
                    "prefix_evictions": prefix.evictions if prefix is not None else 0,
                    "prefix_shared_blocks": prefix.shared_blocks if prefix is not None else 0,
                    "prefix_cache": prefix.stats() if prefix is not None else None,
                    "cuda_graph": graph}
