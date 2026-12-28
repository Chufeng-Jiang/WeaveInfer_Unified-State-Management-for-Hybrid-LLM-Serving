"""Publish only committed rows. Replay and intermediate prefill never resample."""

from __future__ import annotations

import time

from weaveinfer.core.request import Event, State
from weaveinfer.execution.sampling.sampler import sample


class OutputProcessor:
    def __init__(self, tokenizer, eos_ids, metrics):
        self.tokenizer = tokenizer
        self.eos_ids = eos_ids
        self.metrics = metrics

    @staticmethod
    def terminal(req, state, reason, error):
        if state is State.FAILED:
            req.events.put(Event("error", error=error or reason, finish_reason=reason))
        else:
            # Emit remaining stable text on the terminal event, if needed.
            remaining = req.text[len(req.emitted_text) :] if req.text.startswith(req.emitted_text) else ""
            if remaining:
                req.emitted_text += remaining
                req.events.put(Event("token", text=remaining))
            req.events.put(Event("done", finish_reason=reason))

    def publish(self, planned, result, running, insert_prefix, finish):
        outputs, greedy = result.outputs, result.greedy
        for index, (chunk, logits) in enumerate(zip(planned, outputs, strict=True)):
            req = running[chunk.request_id]
            if req.replaying:
                req.replayed_tokens += len(chunk.input_ids)
            req.cached_tokens += len(chunk.input_ids)
            req.record_recovery()
            insert_prefix(req)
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
            req.text = self.tokenizer.decode(
                req.generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            # Don't emit a temporary Unicode replacement character
            # that may be completed by following byte-level tokens.
            stable = req.text.rstrip("\ufffd")
            delta = stable[len(req.emitted_text) :] if stable.startswith(req.emitted_text) else ""
            if delta:
                req.emitted_text += delta
                req.events.put(Event("token", text=delta, token_id=tid))
            if self.metrics.registry is not None:
                self.metrics.tokens.inc()
            if tid in self.eos_ids:
                finish(req, State.FINISHED, "stop")
            elif len(req.generated_ids) >= req.max_tokens:
                finish(req, State.FINISHED, "length")
