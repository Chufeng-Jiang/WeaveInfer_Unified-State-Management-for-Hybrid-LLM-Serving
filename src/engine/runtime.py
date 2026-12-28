"""Single-GPU engine. All request and lease mutations share one lock."""

from __future__ import annotations

import logging
import threading
import time

import torch

from weaveinfer.core.batch import ExecutionBatch
from weaveinfer.core.config import EngineConfig
from weaveinfer.core.errors import UnavailableError
from weaveinfer.core.request import TERMINAL, Event, Request, State
from weaveinfer.engine.output_processor import OutputProcessor
from weaveinfer.engine.request_manager import RequestManager
from weaveinfer.engine.resources import EngineResources
from weaveinfer.engine.worker import CancellationGate, InferenceWorker
from weaveinfer.execution.executor import ModelExecutor
from weaveinfer.execution.state import ExecutionState
from weaveinfer.observability.metrics import RuntimeMetrics
from weaveinfer.observability.step import step_record
from weaveinfer.observability.traces import TraceWriter, nvtx
from weaveinfer.scheduler.policies import Scheduler
from weaveinfer.scheduler.reservation import BatchPlanner
from weaveinfer.scheduler.state_aware import StateAwareScheduler

logger = logging.getLogger(__name__)


class Engine:
    def __init__(self, config: EngineConfig, adapter):
        self.config = config
        self.adapter = adapter
        self.tokenizer = adapter.tokenizer
        if self.tokenizer is None:
            raise ValueError("adapter.tokenizer required")
        self.execution = ExecutionState.from_config(config, adapter)
        resources = EngineResources(config, adapter, self.execution)
        self.cache, self.cost = resources.cache, resources.cost
        self.hybrid_state, self.checkpoints = resources.hybrid_state, resources.checkpoints
        self.prefix_cache, self.prefix_index = resources.prefix_cache, resources.prefix_index
        self.prefix_saved_tokens = 0
        self.executor = ModelExecutor(adapter, config, self.cache, self.execution)
        self.graph_manager = self.executor.graph_manager
        self.graph_scratch_blocks = self.executor.graph_scratch_blocks
        if config.scheduler_policy in ("state_aware", "memory_aware", "auto"):
            self.scheduler = StateAwareScheduler(
                config, self.cost, self.cache, self.checkpoints, capabilities=self.execution.capabilities
            )
        else:
            self.scheduler = Scheduler(
                config.scheduler_policy,
                config.max_num_batched_tokens,
                config.ttft_slo_ms,
                config.itl_slo_ms,
                config.prefill_chunk_size,
            )
        self.lock = threading.RLock()
        self.cancellations = CancellationGate()
        self.shutdown = threading.Event()
        self.worker: threading.Thread | None = None
        self.fault: str | None = None
        self.step_index = 0
        self.trace_error: str | None = None
        self.trace = TraceWriter(config.trace_dir)
        self.trace.metadata(config)
        self.metrics = RuntimeMetrics()
        self.requests = RequestManager(config, self.tokenizer, self.metrics)
        self.waiting, self.running = self.requests.waiting, self.requests.running
        self.all_requests = self.requests.all_requests
        self.planner = BatchPlanner(resources, self.scheduler, self.metrics)
        self._update_metrics()
        eos = adapter.config.eos_token_id
        self.eos_ids = set(eos) if isinstance(eos, (list, tuple, set)) else ({eos} if eos is not None else set())

        self.output = OutputProcessor(self.tokenizer, self.eos_ids, self.metrics)

    @property
    def request_sequence(self):
        return self.requests.request_sequence

    @property
    def completed_count(self):
        return self.requests.completed_count

    @property
    def cancelled_count(self):
        return self.requests.cancelled_count

    def start(self) -> None:
        with self.lock:
            if self.worker and self.worker.is_alive():
                return
            if self.fault is not None:
                raise UnavailableError("cannot restart a failed engine")
            self.shutdown.clear()
            self.worker = InferenceWorker(
                self.step,
                self.shutdown,
                self.config.idle_sleep_seconds,
                lambda: self.fault is not None,
                self._fail,
            )
            self.worker.start()

    @property
    def ready(self) -> bool:
        return bool(self.worker and self.worker.is_alive() and not self.shutdown.is_set() and not self.fault)

    def _record(self, name, data):
        # Keep serving after a trace sink fails, but make lost telemetry visible.
        if self.trace_error is not None:
            return
        try:
            self.trace.write(name, data)
        except Exception as exc:  # optional telemetry is isolated from request completion
            self.trace_error = f"{type(exc).__name__}: {exc}"
            logger.exception("Disabling failed %s trace sink", name)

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

    def submit(
        self,
        prompt: str,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 0,
        priority: int = 0,
        seed: int | None = None,
    ) -> Request:
        ids = self.requests.encode(prompt, max_tokens, temperature, top_k, self.graph_scratch_blocks)
        with self.lock:
            # Synchronous callers can submit and drive step() without starting a thread.
            if self.shutdown.is_set() or self.fault or (self.worker is not None and not self.worker.is_alive()):
                raise UnavailableError("engine is not accepting requests")
            return self.requests.enqueue(ids, max_tokens, temperature, top_k, priority, seed)

    def cancel(self, request_id: str) -> bool:
        with self.cancellations.pending(), self.lock:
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
        req.finished_at = time.monotonic()
        req.finish_reason = reason
        req.error = error
        self._release(req.request_id)
        self.requests.detach(req)
        if not self.waiting and self.checkpoints and self.checkpoints.predictions:
            self.checkpoints.prefetch(())
        req.transition(state)
        self.output.terminal(req, state, reason, error)
        self.requests.completed(req, state, reason)
        self._record("requests", req.snapshot())

    def _reuse(self, req, restored):
        req.cached_tokens = restored
        req.effective_reused_tokens = max(req.effective_reused_tokens, restored)
        req.record_recovery()
        req.prefix_cache_hit = True
        req.saved_prefill_tokens += restored
        self.prefix_saved_tokens += restored
        if self.metrics.registry is not None:
            self.metrics.prefix_hits.inc()
            self.metrics.prefix_saved.inc(restored)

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
                    self._reuse(req, restored)
                self.checkpoints.notice(req)
            if self.prefix_cache is not None and req.request_id not in self.cache.tables:
                match = self.prefix_cache.lookup(req.prompt_ids, self._prefix_identity())
                if match is not None:
                    self.cache.attach_prefix(req.request_id, match.block_ids)
                    self._reuse(req, match.cached_tokens)
            if isinstance(self.scheduler, StateAwareScheduler):
                self.scheduler.record_admission(req.cached_tokens > 0)
            req.transition(State.RUNNING)
            self.running[req.request_id] = req

    def _prefix_identity(self) -> tuple:
        layout = self.cache.layout
        return (
            self.config.model,
            self.config.model_revision,
            layout.layers,
            layout.kv_heads,
            layout.head_dim,
            layout.block_size,
            str(self.cache.dtype),
        )

    def _maybe_insert_prefix(self, req: Request) -> None:
        if self.checkpoints:
            # Only prompt boundaries can become checkpoints. Skip the
            # batch-wide deadline scan for every subsequent decode token.
            if req.cached_tokens > len(req.prompt_ids):
                return
            deadline = min(
                (
                    (r.last_token_at + self.config.itl_slo_ms / 1000)
                    for r in self.running.values()
                    if r.last_token_at is not None
                ),
                default=float("inf"),
            )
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

    def _release(self, key):
        if self.hybrid_state:
            if key in self.cache.recurrent:
                self.hybrid_state.release(key)
        else:
            self.cache.free_request(key)

    def _preempt(self, victim: Request) -> None:
        self._release(victim.request_id)
        self.requests.preempt(victim, self.step_index)

    def _state_stats(self):
        return {
            "hybrid_state": self.hybrid_state.stats() if self.hybrid_state else None,
            "checkpoints": self.checkpoints.stats() if self.checkpoints else None,
            "cost_model": self.cost.stats(),
            **self.execution.stats(),
            "scheduler": self.scheduler.stats()
            if isinstance(self.scheduler, StateAwareScheduler)
            else {"policy": self.config.scheduler_policy},
            "waiting": len(self.waiting),
            "running": len(self.running),
            "prefix_cache_hits": self.prefix_index.hits if self.prefix_index is not None else 0,
            "prefix_saved_tokens": self.prefix_saved_tokens,
            "prefix_evictions": self.prefix_index.evictions if self.prefix_index is not None else 0,
            "prefix_shared_blocks": self.prefix_index.shared_blocks if self.prefix_index is not None else 0,
            "prefix_cache": self.prefix_index.stats() if self.prefix_index is not None else None,
            "cuda_graph": self.graph_manager.stats() if self.graph_manager is not None else None,
        }

    def _plan(self, leases):
        if not self.running and not self.waiting:
            return []
        if isinstance(self.scheduler, StateAwareScheduler):
            self.scheduler.begin_step(self.running.values(), self.waiting)
        self._admit()
        if self.checkpoints and self.checkpoints.cold:
            self.checkpoints.prefetch(self.waiting)
        if not self.running:
            return []
        with nvtx("sched/select"):
            proposed = self.scheduler.plan(list(self.running.values()))
        with nvtx("kv/reserve"):
            return self.planner.reserve(proposed, leases, self.running, self.step_index, self._preempt)

    @torch.inference_mode()
    def step(self) -> bool:
        self.cancellations.wait()
        with self.lock:
            if self.fault or self.shutdown.is_set():
                return False
            leases = []
            planned = []
            launched = False
            publishing = False
            try:
                step_start = time.perf_counter()
                planned = self._plan(leases)
                if not planned:
                    return False
                batch = ExecutionBatch.from_plan(planned, self.running)
                estimate = self.cost.estimate(*batch.features)
                scheduler_ms = (time.perf_counter() - step_start) * 1000.0
                launched = True
                result = self.executor.execute(planned, self.running, batch.new_tokens)
                self.cost.observe(*batch.features, result.model_ms)
                for lease in leases:
                    self.hybrid_state.commit(lease)
                # Output is irreversible. OOM recovery must never publish one token twice.
                publishing = True
                self.output.publish(planned, result, self.running, self._maybe_insert_prefix, self._finish)
            except Exception as ex:  # noqa: BLE001 - fail closed on worker errors
                for lease in reversed(leases):
                    self.hybrid_state.abort(lease, after_write=launched)
                # A failed in-place update cannot be reused. Only retry an OOM
                # before sampling or publishing any output, with a bounded replay.
                if (
                    isinstance(ex, torch.OutOfMemoryError)
                    and leases
                    and not publishing
                    and planned
                    and all(self.running[c.request_id].recovery_attempts == 0 for c in planned)
                ):
                    for c in planned:
                        req = self.running[c.request_id]
                        req.recovery_attempts += 1
                        self._preempt(req)
                    return False
                self._fail(ex)
                return False
            finally:
                self._update_metrics()
            self.step_index += 1
            if self.config.trace_steps and self.trace_error is None:
                executor_ms = (time.perf_counter() - result.started) * 1000.0
                delta = self.graph_manager.stats_delta(result.graph_before) if self.graph_manager else None
                record = step_record(
                    self.config,
                    batch,
                    result,
                    step=self.step_index,
                    started=step_start,
                    scheduler_ms=scheduler_ms,
                    executor_wall_ms=executor_ms,
                    graph_delta=delta,
                    estimate=estimate,
                )
                self._record("steps", {**self._state_stats(), "kv_used_blocks": self.cache.used_blocks, **record})
            return True

    def _fail(self, exc):
        """Close admission before waking clients. A bad release must not strand peers."""
        with self.lock:
            if self.fault is None:
                self.fault = f"{type(exc).__name__}: {exc}"
            for req in list(self.all_requests.values()):
                try:
                    self._finish(req, State.FAILED, "error", self.fault)
                except Exception:  # drain every client even if a resource is broken
                    logger.exception("Failed to release request %s", req.request_id)
                    if req.state not in TERMINAL:
                        req.transition(State.FAILED)
                        req.error, req.finish_reason = self.fault, "error"
                        req.finished_at = time.monotonic()
                        req.events.put(Event("error", error=self.fault, finish_reason="error"))
                    self.all_requests.pop(req.request_id, None)
            self.waiting.clear()
            self.running.clear()
            if self.checkpoints:
                self.checkpoints.clear()
            if self.prefix_cache is not None:
                self.prefix_cache.evict(self.config.prefix_cache_max_entries)

    def snapshot(self):
        with self.lock:
            return {
                **self._state_stats(),
                "cache_used_blocks": self.cache.used_blocks,
                "cache_free_blocks": self.cache.free_blocks,
                "steps": self.step_index,
                "fault": self.fault,
                "trace_error": self.trace_error,
                "requests_total": self.request_sequence,
                "requests_completed": self.completed_count,
                "requests_cancelled": self.cancelled_count,
            }
