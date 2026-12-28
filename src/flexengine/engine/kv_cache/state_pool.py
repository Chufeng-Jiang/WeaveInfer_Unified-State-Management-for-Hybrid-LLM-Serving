"""Fixed device storage for convolution, DeltaNet and Mamba-2 states.

The engine serializes pool operations. Tensor views are borrowed until the
next stream handoff or retirement. A newly acquired slot is uninitialized:
the first prefill must overwrite every layer before using its previous state.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import torch

from flexengine.engine.kv_cache.allocator import CacheExhausted


@dataclass(frozen=True)
class StateLayout:
    layer_indices: tuple[int, ...]
    conv_shape: tuple[int, int]
    recurrent_shape: tuple[int, int, int]

    def __post_init__(self) -> None:
        if not self.layer_indices or len(set(self.layer_indices)) != len(self.layer_indices):
            raise ValueError("Expected distinct linear layer indices")
        if min(self.layer_indices) < 0 or min(*self.conv_shape, *self.recurrent_shape) <= 0:
            raise ValueError("Invalid linear state dimensions")

    @classmethod
    def from_config(cls, config) -> StateLayout:
        layers = tuple(i for i, kind in enumerate(config.layer_types) if kind == "linear_attention")
        if getattr(config, "model_type", None) == "nemotron_h":
            hidden = config.mamba_num_heads * config.mamba_head_dim
            channels = hidden + 2 * config.n_groups * config.ssm_state_size
            state = (config.mamba_num_heads, config.mamba_head_dim, config.ssm_state_size)
            return cls(layers, (channels, config.conv_kernel), state)
        k_heads, v_heads = config.linear_num_key_heads, config.linear_num_value_heads
        k_dim, v_dim = config.linear_key_head_dim, config.linear_value_head_dim
        channels = 2 * k_heads * k_dim + v_heads * v_dim
        return cls(layers, (channels, config.linear_conv_kernel_dim), (v_heads, k_dim, v_dim))

    def bytes_per_slot(self, dtype: torch.dtype) -> int:
        conv_bytes = math.prod(self.conv_shape) * dtype.itemsize
        return len(self.layer_indices) * (conv_bytes + math.prod(self.recurrent_shape) * torch.float32.itemsize)


@dataclass(frozen=True)
class Slot:
    id: int
    generation: int
    owner: str
    role: Literal["active", "snapshot"]
    ready_event: torch.cuda.Event | None = field(default=None, compare=False, repr=False)

    @property
    def ready(self) -> bool:
        """A snapshot may be published only after its copy has completed."""
        return self.ready_event is None or self.ready_event.query()


class StatePool:
    """One owner per slot. KV pages have an independent physical budget."""

    def __init__(self, layout: StateLayout, capacity: int, device, dtype: torch.dtype):
        if capacity <= 0:
            raise ValueError("State pool capacity must be positive")
        self.layout = layout
        self.capacity = capacity
        self.bytes_per_slot = layout.bytes_per_slot(dtype)
        self.reserved_bytes = capacity * self.bytes_per_slot
        self._index = {layer: i for i, layer in enumerate(layout.layer_indices)}
        shape = (capacity, len(layout.layer_indices))
        # Normal tensors also allow initialization from outside inference_mode.
        with torch.inference_mode(False):
            self.conv = torch.empty((*shape, *layout.conv_shape), device=device, dtype=dtype)
            self.recurrent = torch.empty((*shape, *layout.recurrent_shape), device=device, dtype=torch.float32)
        self.fast_copy = False
        self.device = self.conv.device
        self._free = deque(range(capacity))
        self._generation = [0] * capacity
        self._live: dict[int, Slot] = {}
        self._pending: dict[int, torch.cuda.Event] = {}
        stream = torch.cuda.current_stream(self.device) if self.conv.is_cuda else None
        self._streams = [stream] * capacity
        self._active = 0
        self._peak_active = 0

    def reap(self) -> int:
        """Return only slots whose last device use has finished, without blocking."""
        if not self._pending:
            return 0
        completed = [i for i, event in self._pending.items() if event.query()]
        for i in completed:
            del self._pending[i]
            self._free.append(i)
        return len(completed)

    @property
    def free_slots(self) -> int:
        self.reap()
        return len(self._free)

    def _allocate(self, owner: str, snapshot: bool) -> Slot:
        if not self.free_slots:
            raise CacheExhausted("No free linear state slots")
        event = torch.cuda.Event() if snapshot and self.conv.is_cuda else None
        i = self._free.popleft()
        self._generation[i] += 1
        slot = Slot(i, self._generation[i], owner, "snapshot" if snapshot else "active", event)
        self._live[i] = slot
        if not snapshot:
            self._active += 1
            self._peak_active = max(self._peak_active, self._active)
        return slot

    def acquire(self, owner: str) -> Slot:
        return self._allocate(owner, snapshot=False)

    def _bind(self, slot: Slot, check_stream: bool = True) -> None:
        # An opaque handle must belong to this pool as well as this generation.
        if self._live.get(slot.id) is not slot:
            raise ValueError("Stale or foreign state slot")
        if check_stream and self.conv.is_cuda:
            current = torch.cuda.current_stream(self.device)
            previous = self._streams[slot.id]
            if current != previous:
                if previous is not None:
                    current.wait_stream(previous)
                self.conv.record_stream(current)
                self.recurrent.record_stream(current)
                self._streams[slot.id] = current

    def validate(self, slot: Slot, *, check_stream: bool = True) -> None:
        """Validate an active handle and establish ordering before using cached views."""
        if slot.role != "active":
            raise ValueError("Snapshot state is immutable")
        self._bind(slot, check_stream)

    def views(self, slot: Slot, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return batch-one writable views indexed by original decoder layer."""
        self.validate(slot)
        layer = self._index[layer_idx]
        row = slice(slot.id, slot.id + 1)
        return self.conv[row, layer], self.recurrent[row, layer]

    def warmup_copy(self) -> None:
        """Compile supported copy kernels without allocating or mutating slots."""
        if self.fast_copy and self.conv.is_cuda:
            from flexengine.inference.kernels.state_copy import warmup_slot_copy

            warmup_slot_copy(self.conv, self.recurrent)

    def _copy_slots(self, pairs: list[tuple[int, int]]) -> None:
        if self.fast_copy and self.conv.is_cuda:
            from flexengine.inference.kernels.state_copy import copy_slot_pairs

            copy_slot_pairs(self.conv, self.recurrent, pairs)
        else:
            for src, dst in pairs:
                self.conv[dst].copy_(self.conv[src])
                self.recurrent[dst].copy_(self.recurrent[src])

    def clone(self, slot: Slot, owner: str, *, snapshot: bool = True) -> Slot:
        """Save an immutable copy or restore a private mutable copy."""
        return self.clone_many([slot], [owner], snapshot=snapshot)[0]

    def clone_many(
        self, slots: Sequence[Slot], owners: Sequence[str], *, snapshot: bool = True,
    ) -> list[Slot]:
        """Reserve and publish all clones together, or retire every new slot.

        Several requests may fork from one snapshot. Only snapshots can
        share an owner label. A source always belongs to this pool and stays
        live, pinned to the copy stream, until its caller retires it.
        """
        if len(slots) != len(owners):
            raise ValueError("one owner is required per slot")
        if not slots:
            return []
        if not snapshot:
            names = set(owners)
            if len(names) != len(owners) or any(s.role == "active" and s.owner in names for s in self._live.values()):
                raise ValueError("an active copy must have a unique owner")
        for slot in slots:
            self._bind(slot, check_stream=False)
        if self.free_slots < len(slots):
            raise CacheExhausted("No free linear state slots")
        targets = []
        peak = self._peak_active
        try:
            for slot in slots:
                self._bind(slot)
            for owner in owners:
                target = self._allocate(owner, snapshot)
                targets.append(target)
                self._bind(target)
            self._copy_slots([(s.id, t.id) for s, t in zip(slots, targets, strict=True)])
            for target in targets:
                if target.ready_event is not None:
                    target.ready_event.record(self._streams[target.id])
        except Exception:
            # A copy might already have been queued. Reuse only after its
            # stream fence, even if a later copy or event record failed.
            for target in targets:
                self.retire(target)
            self._peak_active = peak
            raise
        return targets

    def recycle_snapshot(self, slot: Slot) -> None:
        """Transfer an evicted slot to the allocating stream without a CPU fence.

        The copy stream may still be reading it. Preserve the stream handoff in
        _streams so the next _bind waits for those reads before reuse.
        """
        if slot.role != "snapshot":
            raise ValueError("only immutable snapshots can be recycled")
        self._bind(slot, check_stream=False)
        del self._live[slot.id]
        self._free.append(slot.id)

    def retire(self, slot: Slot) -> bool:
        """Idempotently invalidate the handle and fence reuse on the last stream."""
        if self._live.get(slot.id) is not slot:
            return False
        stream = self._streams[slot.id]
        if stream is None:
            self._free.append(slot.id)
        else:
            self._pending[slot.id] = stream.record_event()
            self._streams[slot.id] = None
        del self._live[slot.id]
        if slot.role == "active":
            self._active -= 1
        return True

    def stats(self) -> dict[str, int]:
        return {
            "capacity": self.capacity,
            "free": self.free_slots,
            "active": self._active,
            "snapshots": len(self._live) - self._active,
            "pending": len(self._pending),
            "peak_active": self._peak_active,
            "bytes_per_slot": self.bytes_per_slot,
            "reserved_bytes": self.reserved_bytes,
        }

    def assert_invariants(self) -> None:
        slots = [*self._free, *self._live, *self._pending]
        assert len(slots) == self.capacity and set(slots) == set(range(self.capacity))
        assert self._active == sum(s.role == "active" for s in self._live.values())
        assert all(s.id == i and s.generation == self._generation[i] for i, s in self._live.items())
        assert self.conv.nbytes + self.recurrent.nbytes == self.reserved_bytes
