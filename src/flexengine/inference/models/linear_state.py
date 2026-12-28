"""Request-local Gated DeltaNet over preallocated state pool views."""
from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import torch
from torch.nn import functional as F

from flexengine.inference.attention.paged import attention_for_request
from flexengine.operations.observability.traces import nvtx

if TYPE_CHECKING:
    from flexengine.engine.kv_cache.state_pool import Slot, StatePool


class _LayerViews(NamedTuple):
    # Transformers 5.19 reads these directly. Neither a backend nor a caller
    # should replace a view with a freshly allocated tensor on an update.
    conv_states: tuple[torch.Tensor]
    recurrent_states: tuple[torch.Tensor]
    record_past: bool = False


class LinearState:
    """The subset of the Transformers cache API used by Gated DeltaNet.

    An acquired slot contains arbitrary data. Until each layer's first update
    its getters return None. Only a clone of a completed state may start ready.
    """

    def __init__(self, pool: StatePool, slot: Slot, *, initialized: bool = False):
        self.pool = pool
        self.slot = slot
        layers = {}
        for idx in pool.layout.layer_indices:
            conv, recurrent = pool.views(slot, idx)
            layers[idx] = _LayerViews((conv,), (recurrent,))
        self._layers = MappingProxyType(layers)
        self._ready = set(layers) if initialized else set()

    @property
    def layers(self):
        self.pool.validate(self.slot, check_stream=False)
        return self._layers

    def has_previous_state(self, layer_idx: int | None = None, state_idx: int = 0) -> bool:
        self.pool.validate(self.slot, check_stream=False)
        if layer_idx is None:
            # OLMo Hybrid (Transformers 5.19) queries the last linear layer.
            layer_idx = self.pool.layout.layer_indices[-1]
        if state_idx != 0 or layer_idx not in self._layers:
            raise IndexError("invalid DeltaNet state index")
        return layer_idx in self._ready

    def mark_initialized(self):
        """Publish a complete direct-slot forward, including a fresh prefill."""
        self._ready.update(self._layers)

    def is_recording_past(self, layer_idx: int) -> bool:
        return False

    # Transformers 5.22 accesses previous states through these getters.
    def get_conv_state(self, layer_idx: int, state_idx: int = 0):
        if self.has_previous_state(layer_idx, state_idx):
            return self._layers[layer_idx].conv_states[0]
        return None

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0):
        if self.has_previous_state(layer_idx, state_idx):
            return self._layers[layer_idx].recurrent_states[0]
        return None

    def update_conv_state(self, conv_states, layer_idx, state_idx=0, conv_kernel_size=None):
        previous = self.has_previous_state(layer_idx, state_idx)
        target = self._layers[layer_idx].conv_states[0]
        width = target.shape[-1]
        if (conv_kernel_size not in (None, width) or conv_states.shape[:-1] != target.shape[:-1]
                or conv_states.dtype != target.dtype or conv_states.device != target.device):
            raise ValueError("convolution state does not match the pool layout")
        # The chunk kernel needs the entire left context. Persist only its tail.
        if previous:
            full = torch.cat((target, conv_states), dim=-1)
        elif conv_states.shape[-1] < width:
            full = F.pad(conv_states, (width - conv_states.shape[-1], 0))
        else:
            full = conv_states
        target.copy_(full[..., -width:])
        return full

    def update_recurrent_state(self, recurrent_states, layer_idx, state_idx=0):
        self.has_previous_state(layer_idx, state_idx)
        target = self._layers[layer_idx].recurrent_states[0]
        if (recurrent_states.shape != target.shape or recurrent_states.dtype != target.dtype
                or recurrent_states.device != target.device):
            raise ValueError("recurrent state does not match the pool layout")
        target.copy_(recurrent_states)
        self._ready.add(layer_idx)
        return target


def gather_linear_states(config, chunks, cache):
    pool = getattr(cache, "state_pool", None)
    if pool is not None:
        # Pool ownership is established atomically with the KV lease.
        # Never silently fall back to a per-request allocation here.
        states = []
        for chunk in chunks:
            state = cache.recurrent.get(chunk.request_id)
            if not isinstance(state, LinearState) or state.pool is not pool:
                raise RuntimeError("hybrid request has no reserved pool state")
            if state.slot.owner != chunk.request_id:
                raise RuntimeError("state slot belongs to a different request")
            pool.validate(state.slot)
            states.append(state)
        return states

    from transformers import DynamicCache

    for chunk in chunks:
        if chunk.start == 0 and chunk.request_id not in cache.recurrent:
            cache.recurrent[chunk.request_id] = DynamicCache(config=config)
    return [cache.recurrent[chunk.request_id] for chunk in chunks]


def pack_rows(chunks, states, cache):
    """Validate all private writes before launching the first in-place kernel.

    The tables are expanded on the device, once for all attention layers.
    Rows contain (first token, count, pool slot, has history).
    """
    page = cache.layout.block_size
    width = max(len(cache.tables[c.request_id]) for c in chunks)
    width = max(32, (width + 31) // 32 * 32)
    rows, tables, tokens, owners, ends = [], [], [], [], []
    slots = set()
    for i, (c, state) in enumerate(zip(chunks, states, strict=True)):
        slot = state.slot.id
        table = cache.tables[c.request_id]
        length = len(c.input_ids)
        start = len(owners)
        if slot in slots:
            raise ValueError("duplicate packed state slot")
        slots.add(slot)
        if c.start < 0 or length < 1 or c.start + length > len(table) * page:
            raise ValueError("invalid packed KV range")
        if state.has_previous_state() != (c.start > 0):
            raise ValueError("packed history does not match chunk position")
        for block in table[c.start // page:(c.start + length - 1) // page + 1]:
            if cache.refs[block] != 1:
                raise RuntimeError("cannot write a shared immutable KV block")
        cached = int(c.start > 0)
        rows.extend((start, length, slot, cached))
        tables.extend(table)
        tables.extend([0] * (width - len(table)))
        tokens.extend([start, slot, cached] * length)
        owners.extend([i] * length)
        ends.append(start + length - 1)
    n = len(chunks)
    metadata = torch.tensor(rows + tokens + tables + owners + ends, device=cache.device, dtype=torch.long)
    rows, tokens, tables, owners, ends = metadata.split((4 * n, len(tokens), width * n, len(owners), n))
    by_token = tables.view(n, width).index_select(0, owners)
    active = torch.ones(len(owners), device=cache.device, dtype=torch.bool)
    return rows.view(n, 4), tokens.view(-1, 3), by_token, active, ends


class _DecodeBatch:
    """One layer of cached, independent single-token rows for the native mixer.

    The mixer updates convolution history in-place and publishes a new FP32
    recurrent tensor. Gather only this layer and scatter to the original views
    in input order. No temporary views escape into the cache or checkpoints.
    """

    def __init__(self, states, idx):
        self.idx = idx
        rows = [s.layers[idx] for s in states]
        self.conv = [row.conv_states[0] for row in rows]
        self.recurrent = [row.recurrent_states[0] for row in rows]
        self.layers = {idx: _LayerViews((torch.cat(self.conv),), (torch.cat(self.recurrent),))}
        self.updated = False

    def has_previous_state(self, layer_idx, state_idx=0):
        if layer_idx != self.idx or state_idx != 0:
            raise IndexError("invalid batched state index")
        return True

    def is_recording_past(self, layer_idx):
        return False

    def get_conv_state(self, layer_idx, state_idx=0):
        self.has_previous_state(layer_idx, state_idx)
        return self.layers[layer_idx].conv_states[0]

    def get_recurrent_state(self, layer_idx, state_idx=0):
        self.has_previous_state(layer_idx, state_idx)
        return self.layers[layer_idx].recurrent_states[0]

    def update_recurrent_state(self, recurrent_states, layer_idx, state_idx=0):
        previous = self.get_recurrent_state(layer_idx, state_idx)
        if (recurrent_states.shape != previous.shape or recurrent_states.dtype != previous.dtype
                or recurrent_states.device != previous.device or self.updated):
            raise ValueError("invalid batched recurrent update")
        self.updated = True
        self.layers[layer_idx] = _LayerViews(self.layers[layer_idx].conv_states, (recurrent_states,))
        return recurrent_states

    def publish(self):
        if not self.updated:
            raise RuntimeError("mixer did not publish the decode state")
        layer = self.layers[self.idx]
        for targets, source in ((self.conv, layer.conv_states[0]), (self.recurrent, layer.recurrent_states[0])):
            for dst, src in zip(targets, source.split(1), strict=True):
                dst.copy_(src)


def run_delta_decode(layer, h, states):
    """Run a cached token per row using one mixer call per layer."""
    mixer = layer.linear_attn
    batch = _DecodeBatch(states, mixer.layer_idx)
    out = mixer(h.unsqueeze(1), cache_params=batch, attention_mask=None)
    batch.publish()
    return out.squeeze(1)


def run_delta(layer, h, lengths, states):
    # Each contiguous subsequence must use only its own convolution history.
    parts = [
        layer.linear_attn(part.unsqueeze(0), cache_params=state, attention_mask=None).squeeze(0)
        for part, state in zip(h.split(lengths), states, strict=True)
    ]
    return torch.cat(parts)


def paged_attention(q, k, v, chunks, cache, page_layer, positions, backend):
    """Write and attend to private page tables for packed text chunks."""
    outputs = []
    offset = 0
    for c in chunks:
        n = len(c.input_ids)
        span = slice(offset, offset + n)
        with nvtx(f"attention/block_table layer={page_layer} len={c.start+n}"):
            cache.write(page_layer, c.request_id, c.start, k[span], v[span])
            outputs.append(attention_for_request(
                q[span], cache, page_layer, c.request_id, c.start + n, positions[span],
                backend=backend,
            ))
        offset += n
    return torch.cat(outputs).flatten(1)
