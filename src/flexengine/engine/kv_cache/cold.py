"""Bounded, per-engine CPU checkpoints with one ordered CUDA transfer stream.

The engine lock serializes host calls. All accesses to pinned rows, packed
staging and codec scratch use the *same* stream, even when a prefetch is
cancelled or a host slot is immediately reused. Only pool slots change
streams. StatePool's ownership fences protect retired and restored rows.
"""
from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from time import perf_counter

import torch

from flexengine.engine.kv_cache.state_pool import Slot, StatePool

_FORMATS = {"fp32": torch.float32, "bf16": torch.bfloat16, "int8": torch.int8}


@dataclass(frozen=True, eq=False)
class ColdSnapshot:
    """An opaque handle. Reusing a host row never revives its previous handle."""

    id: int


def _format(pool, capacity, dtype):
    if type(capacity) is not int or capacity <= 0 or dtype not in _FORMATS:
        raise ValueError("Cold cache requires positive capacity and fp32, bf16 or int8")
    # The scale lives beside, not inside, each row of integer values.
    layout = [(pool.conv.shape[1:], pool.conv.dtype), (pool.recurrent.shape[1:], _FORMATS[dtype])]
    if dtype == "int8":
        layout.append((pool.recurrent.shape[1:-1] + (1,), torch.float32))
    return layout


class ColdStore:
    """Host cache for convolution + recurrent state. The caller owns KV references."""

    def __init__(self, pool: StatePool, capacity: int, dtype: str):
        layout = _format(pool, capacity, dtype)
        self.pool = pool
        self.capacity = capacity
        self.dtype = dtype
        self.stream = torch.cuda.Stream(device=pool.device) if pool.conv.is_cuda else None
        self._free = deque(range(capacity))
        self._live: dict[int, ColdSnapshot] = {}
        # Map from handle to (staging row, H2D completion event). At most two
        # lookahead rows, independent of active capacity and of the CPU budget.
        self._staged: dict[ColdSnapshot, tuple[int, torch.cuda.Event | None]] = {}
        self._timings = deque()
        self._averages = {}
        self.offloads = self.restores = self.prefetches = 0
        self.prefetch_hits = self.prefetch_waits = self.cancelled_prefetches = 0
        self.h2d_bytes = self.d2h_bytes = 0

        # Never pin on demand in a decode step. Allocate staging on the stream
        # that will use it, including the very first write after allocator reuse.
        with torch.inference_mode(False), self._stream():
            self._host = [torch.empty((capacity, *shape), dtype=dt, device="cpu", pin_memory=self.stream is not None)
                          for shape, dt in layout]
            self._stage = [torch.empty((min(2, capacity), *shape), device=pool.device, dtype=dt)
                           for shape, dt in layout]
            # One private D2H row means a recycled hot slot need only wait for
            # packing to finish. Its next generation can run during the DMA.
            self._encoded = [torch.empty(shape, device=pool.device, dtype=dt) for shape, dt in layout]
            self._scratch = torch.empty_like(pool.recurrent[0]) if dtype == "int8" else None
        self.reserved_bytes = sum(t.nbytes for t in self._host)
        self.bytes_per_slot = self.reserved_bytes // capacity
        self.staging_bytes = self.staging_size(pool, capacity, dtype)

    @staticmethod
    def staging_size(pool: StatePool, capacity: int, dtype: str) -> int:
        """Bytes outside the state pool, including compression scratch."""
        layout = _format(pool, capacity, dtype)
        sizes = [shape.numel() * dt.itemsize for shape, dt in layout]
        scratch = pool.recurrent[0].nbytes if dtype == "int8" else 0
        return (min(2, capacity) + 1) * sum(sizes) + scratch

    @property
    def free_slots(self):
        return len(self._free)

    def _stream(self):
        return torch.cuda.stream(self.stream) if self.stream is not None else nullcontext()

    def _require(self, handle):
        if self._live.get(handle.id) is not handle:
            raise ValueError("Stale or foreign cold snapshot")

    def _start(self):
        if self.stream is None:
            return perf_counter()
        return self.stream.record_event(torch.cuda.Event(enable_timing=True))

    def _observe(self, field, elapsed_ms):
        self._averages[field] = 0.8 * self._averages.get(field, elapsed_ms) + 0.2 * elapsed_ms

    def _finish(self, field, start):
        if self.stream is None:
            self._observe(field, 1000 * (perf_counter() - start))
            return None
        end = self.stream.record_event(torch.cuda.Event(enable_timing=True))
        self._timings.append((field, start, end))
        self._poll()
        return end

    def _poll(self):
        while self._timings and self._timings[0][2].query():
            field, start, end = self._timings.popleft()
            self._observe(field, start.elapsed_time(end))

    @property
    def save_ms(self):
        self._poll()
        return self._averages.get("save", self.bytes_per_slot / 12e6)

    @property
    def restore_ms(self):
        """Estimated cost of an unprefetched restore, including decompression."""
        self._poll()
        return self._averages.get("h2d", self.bytes_per_slot / 12e6) + self._averages.get("unpack", 0.0)

    def _pack(self, slot):
        self._encoded[0].copy_(self.pool.conv[slot.id])
        recurrent = self.pool.recurrent[slot.id]
        values = self._encoded[1]
        if self.dtype != "int8":
            values.copy_(recurrent)
        else:
            # Symmetric signed INT8 along the last state dimension. Keep
            # scales in FP32. Zero rows remain exactly zero after unpacking.
            tmp, scales = self._scratch, self._encoded[2]
            torch.abs(recurrent, out=tmp)
            torch.amax(tmp, dim=-1, keepdim=True, out=scales)
            scales.div_(127).clamp_min_(torch.finfo(torch.float32).tiny)
            torch.div(recurrent, scales, out=tmp)
            values.copy_(tmp.round_().clamp_(-127, 127))

    @torch.inference_mode()
    def offload(self, slot: Slot) -> ColdSnapshot | None:
        """Queue a private copy. The caller can immediately retire the source."""
        self.pool._bind(slot, check_stream=False)
        if not self._free:
            return None
        i = self._free[0]
        with self._stream():
            self.pool._bind(slot)
            start = self._start()
            self._pack(slot)
        # Bind back *before* enqueueing DMA. This records the pool's last
        # read on the copy stream, then enqueues a wait on the caller's
        # stream. No later transfer uses storage from the pool itself.
        self.pool._bind(slot)
        with self._stream():
            for host, source in zip(self._host, self._encoded, strict=True):
                host[i].copy_(source, non_blocking=True)
            self._finish("save", start)
        handle = ColdSnapshot(self._free.popleft())
        self._live[i] = handle
        self.offloads += 1
        self.d2h_bytes += self.bytes_per_slot
        return handle

    def _load(self, handle, row):
        start = self._start()
        for buf, host in zip(self._stage, self._host, strict=True):
            buf[row].copy_(host[handle.id], non_blocking=True)
        done = self._finish("h2d", start)
        self.h2d_bytes += self.bytes_per_slot
        return done

    def _available_row(self):
        occupied = {index for index, _ in self._staged.values()}
        return next((row for row in range(len(self._stage[0])) if row not in occupied), None)

    @torch.inference_mode()
    def prefetch(self, handle: ColdSnapshot) -> bool:
        """Return True only for a new transfer. Never evict a pending prediction."""
        self._require(handle)
        row = self._available_row()
        if handle in self._staged or row is None:
            return False
        with self._stream():
            done = self._load(handle, row)
        self._staged[handle] = row, done
        self.prefetches += 1
        return True

    def ready(self, handle: ColdSnapshot) -> bool:
        """Whether a submitted prefetch has completed, without waiting for it."""
        staged = self._staged.get(handle)
        return staged is not None and (staged[1] is None or staged[1].query())

    @torch.inference_mode()
    def restore(self, handle: ColdSnapshot, target: Slot) -> None:
        """Consume a prediction or demand-load, then return the slot to the caller's stream."""
        self._require(handle)
        self.pool.validate(target, check_stream=False)
        with self._stream():
            if handle in self._staged:
                if self.ready(handle):
                    self.prefetch_hits += 1
                else:
                    self.prefetch_waits += 1
                row, _ = self._staged.pop(handle)
            else:
                row = self._available_row()
                if row is None:
                    # Demand takes precedence over the oldest prediction.
                    oldest = next(iter(self._staged))
                    row = self._staged[oldest][0]
                    self.cancel_prefetch(oldest)
                self._load(handle, row)
            self.pool.validate(target)
            start = self._start()
            self.pool.conv[target.id].copy_(self._stage[0][row])
            state = self.pool.recurrent[target.id]
            state.copy_(self._stage[1][row])
            if self.dtype == "int8":
                state.mul_(self._stage[2][row])
            self._finish("unpack", start)
        # A stream wait, not a host barrier. The target remains safe to
        # retire on either successful return or a partial-copy exception.
        self.pool.validate(target)
        self.restores += 1

    def cancel_prefetch(self, handle: ColdSnapshot) -> bool:
        if self._staged.pop(handle, None) is None:
            return False
        self.cancelled_prefetches += 1
        return True

    def drop(self, handle: ColdSnapshot) -> bool:
        if self._live.get(handle.id) is not handle:
            return False
        self.cancel_prefetch(handle)
        del self._live[handle.id]
        self._free.append(handle.id)
        return True

    def clear(self):
        for handle in list(self._live.values()):
            self.drop(handle)
        if self.stream is not None:
            self.stream.synchronize()
        self._poll()

    def stats(self):
        self._poll()
        return {
            "dtype": self.dtype, "capacity": self.capacity, "entries": len(self._live),
            "free": self.free_slots, "staged": len(self._staged),
            "bytes_per_slot": self.bytes_per_slot, "reserved_bytes": self.reserved_bytes,
            "staging_bytes": self.staging_bytes, "used_bytes": len(self._live) * self.bytes_per_slot,
            "offloads": self.offloads, "restores": self.restores, "prefetches": self.prefetches,
            "prefetch_hits": self.prefetch_hits, "prefetch_waits": self.prefetch_waits,
            "cancelled_prefetches": self.cancelled_prefetches,
            "d2h_bytes": self.d2h_bytes, "h2d_bytes": self.h2d_bytes,
            "save_ms": self.save_ms, "restore_ms": self.restore_ms,
            "h2d_ms": self._averages.get("h2d"), "unpack_ms": self._averages.get("unpack"),
        }
