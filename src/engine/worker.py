"""Single-owner execution thread. All lifecycle transitions stay with Engine."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from contextlib import contextmanager


class CancellationGate:
    """Let pending cancellations acquire the engine lock before another forward.

    RLock makes no fairness guarantee. Announce cancellation outside that lock,
    and never wait for a canceller while holding the engine lock.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._pending = 0

    @contextmanager
    def pending(self):
        with self._condition:
            self._pending += 1
        try:
            yield
        finally:
            with self._condition:
                self._pending -= 1
                if self._pending == 0:
                    self._condition.notify_all()

    def wait(self):
        with self._condition:
            self._condition.wait_for(lambda: self._pending == 0)


class InferenceWorker(threading.Thread):
    def __init__(
        self,
        step: Callable[[], bool],
        shutdown: threading.Event,
        idle_seconds: float,
        failed: Callable[[], bool],
        on_failure: Callable[[Exception], None],
    ):
        super().__init__(name="weaveinfer-cuda-worker", daemon=True)
        self.step = step
        self.shutdown = shutdown
        self.idle_seconds = idle_seconds
        self.failed = failed
        self.on_failure = on_failure

    def run(self):
        try:
            while not self.shutdown.is_set() and not self.failed():
                if not self.step():
                    self.shutdown.wait(self.idle_seconds)
        except Exception as exc:  # fail all waiting clients even outside forward
            logging.getLogger(__name__).exception("Inference worker stopped unexpectedly")
            self.on_failure(exc)
