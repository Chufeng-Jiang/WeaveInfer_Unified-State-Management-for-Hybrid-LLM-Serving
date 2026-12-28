"""Per-engine request queues. Mutations are serialized by the engine lock."""

from __future__ import annotations

import time
import uuid
from collections import OrderedDict, deque

import torch

from flexengine.core.config import EngineConfig
from flexengine.core.errors import BusyError
from flexengine.core.request import Request, State


class RequestManager:
    def __init__(self, config: EngineConfig, tokenizer, metrics):
        self.config = config
        self.tokenizer = tokenizer
        self.metrics = metrics
        self.waiting: deque[Request] = deque()
        self.running: OrderedDict[str, Request] = OrderedDict()
        self.all_requests: dict[str, Request] = {}
        self.request_sequence = 0
        self.completed_count = 0
        self.cancelled_count = 0

    def encode(self, prompt, max_tokens, temperature, top_k, scratch_blocks):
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
            raise ValueError(
                f"prompt tokens ({len(ids)}) + max_tokens ({max_tokens}) exceeds max_model_len ({self.config.max_model_len})"
            )
        if scratch_blocks:
            # Graph padding uses pinned pages that no request can reclaim.
            usable = (self.config.kv_num_blocks - len(scratch_blocks)) * self.config.kv_block_size
            # The final sampled token is never written to the cache.
            if len(ids) + max_tokens - 1 > usable:
                raise ValueError(f"request exceeds KV capacity after CUDA Graph reservation ({usable})")
        return ids

    def enqueue(self, ids, max_tokens, temperature, top_k, priority, seed):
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

    def detach(self, req):
        self.running.pop(req.request_id, None)
        # A failed prefix restore can leave an admitted request between queues.
        if req.state in (State.WAITING, State.PREEMPTED) and req in self.waiting:
            self.waiting.remove(req)

    def completed(self, req, state, reason):
        self.all_requests.pop(req.request_id, None)
        self.completed_count += 1
        self.cancelled_count += int(state is State.CANCELLED)
        if self.metrics.registry is not None:
            self.metrics.completed.labels(reason=reason).inc()
            self.metrics.e2e.observe(req.finished_at - req.arrived)
            if req.first_token_at:
                self.metrics.ttft.observe(req.first_token_at - req.arrived)

    def preempt(self, victim, step_index):
        victim.pending_recovery.append((victim.cached_tokens, time.monotonic()))
        victim.last_preempt_step = step_index
        victim.cached_tokens = 0
        victim.replaying = bool(victim.generated_ids)
        victim.preemptions += 1
        victim.transition(State.PREEMPTED)
        self.running.pop(victim.request_id, None)
        self.waiting.append(victim)
        if self.metrics.registry is not None:
            self.metrics.preemptions.inc()
