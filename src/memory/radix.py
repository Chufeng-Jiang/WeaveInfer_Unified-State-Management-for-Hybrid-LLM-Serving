"""Compressed token prefixes and physical-page-aware hybrid checkpoint eviction."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from math import inf
from typing import Any

Key = tuple[int, ...]


@dataclass(slots=True)
class _Node:
    edge: Key
    children: dict[int, _Node] = field(default_factory=dict)
    item: tuple[Key, Any] | None = None


class RadixTree:
    """Only terminals own an entry. Branch points need not align with KV pages."""

    def __init__(self, block_size: int = 1):
        if block_size < 1:
            raise ValueError("invalid page size")
        self.block_size = block_size
        self.clear()

    def clear(self):
        self._root = _Node(())
        self._nodes = 1
        self._size = self._edge_tokens = self._logical_tokens = 0

    def __len__(self):
        return self._size

    def insert(self, key: Key, entry) -> None:
        key = tuple(key)
        if not key or len(key) % self.block_size:
            raise ValueError("expected a nonempty page-aligned checkpoint")
        node = self._root
        offset = 0
        while offset < len(key):
            first = key[offset]
            child = node.children.get(first)
            if child is None:
                edge = key[offset:]
                child = _Node(edge)
                node.children[first] = child
                node = child
                self._nodes += 1
                self._edge_tokens += len(edge)
                break
            edge = child.edge
            common = 1
            limit = min(len(edge), len(key) - offset)
            while common < limit and key[offset + common] == edge[common]:
                common += 1
            if common < len(edge):
                # Split even when the new key ends in the middle of an edge.
                child.edge = edge[common:]
                branch = _Node(edge[:common], {child.edge[0]: child})
                node.children[first] = branch
                self._nodes += 1
                node = branch
            else:
                node = child
            offset += common
        if node.item is not None:
            raise ValueError("duplicate checkpoint")
        node.item = (key, entry)
        self._logical_tokens += len(key)
        self._size += 1

    def matches(self, tokens: Sequence[int]) -> Iterator[tuple[Key, Any]]:
        """Visit a single path. Leave at least one prompt token for sampling."""
        found = []
        node = self._root
        offset = 0
        while offset < len(tokens) - 1:
            child = node.children.get(tokens[offset])
            if child is None:
                break
            end = offset + len(child.edge)
            if end >= len(tokens) or tuple(tokens[offset:end]) != child.edge:
                break
            if child.item is not None:
                found.append(child.item)
            offset = end
            node = child
        yield from reversed(found)

    def remove(self, key: Key):
        key = tuple(key)
        path = [self._root]
        offset = 0
        while offset < len(key):
            child = path[-1].children.get(key[offset])
            if child is None or key[offset:offset + len(child.edge)] != child.edge:
                raise KeyError(key)
            path.append(child)
            offset += len(child.edge)
        node = path[-1]
        if node.item is None:
            raise KeyError(key)
        _, entry = node.item
        node.item = None
        self._size -= 1
        self._logical_tokens -= len(key)
        while len(path) > 1:
            node = path.pop()
            if node.item is not None or len(node.children) > 1:
                break
            parent = path[-1]
            if node.children:
                child = next(iter(node.children.values()))
                child.edge = node.edge + child.edge
                parent.children[node.edge[0]] = child
            else:
                del parent.children[node.edge[0]]
                self._edge_tokens -= len(node.edge)
            self._nodes -= 1
        return entry

    def stats(self):
        # Counters keep per-step health snapshots independent of index size.
        return {"entries": self._size, "nodes": self._nodes, "edge_tokens": self._edge_tokens,
                "logical_tokens": self._logical_tokens, "shared_prefix_tokens": self._logical_tokens - self._edge_tokens}


def utility(*, reuse: float, replay_ms: float, restore_ms: float, save_ms: float,
            blocks: Sequence[int], retained_refs: Sequence[int], page_bytes: int, state_bytes: int,
            age_s: float = 0, half_life_s: float = 60, slack_ms: float = inf, incoming: bool = False) -> float:
    """Expected time saved per GPU byte. A cold entry only retains its KV share.

    Each page is charged once across all snapshots retaining it. A proposed
    insertion has yet to acquire its references. If a restore would miss the
    current deadline, discount its positive benefit by the available fraction.
    """
    if not 0 <= reuse <= 1 or half_life_s <= 0 or page_bytes <= 0 or state_bytes < 0:
        raise ValueError("invalid checkpoint cost inputs")
    shares = sum(1 / max(1, retained_refs[b] + int(incoming)) for b in blocks)
    physical = state_bytes + page_bytes * shares
    if physical <= 0:
        raise ValueError("checkpoint has no GPU footprint")
    gain = replay_ms - restore_ms
    if gain > 0 and restore_ms > max(slack_ms, 0.0):
        gain *= max(slack_ms, 0.0) / restore_ms
    probability = reuse * 2 ** (-max(age_s, 0.0) / half_life_s)
    return (probability * gain - save_ms) / physical


def eviction_group(entries: Mapping[Key, Any], refs: Sequence[int], retained_refs: Sequence[int],
                   score: Callable[[Key], float], *, needed: int | None = None) -> tuple[Key, ...]:
    """Select a low-loss owner group releasing at least one idle physical page.

    The allocator owns refcounts. This function only proposes entries, so the
    caller can drop their KV, state and index references together under its lock.
    """
    if needed is not None and needed <= 0:
        return ()
    # Integer ordinals avoid hashing long token tuples once per page.
    keys = []
    owners = defaultdict(list)
    for i, (key, entry) in enumerate(entries.items()):
        keys.append(key)
        for block in entry.blocks:
            if refs[block] == retained_refs[block]:
                owners[block].append(i)
    # Retained references outside this index also prevent physical release.
    counts = Counter(frozenset(group) for b, group in owners.items() if len(group) == retained_refs[b])
    if not counts:
        return ()
    by_owner = defaultdict(list)
    for group, pages in counts.items():
        by_owner[min(group)].append((group, pages))
    losses = {i: max(0.0, score(keys[i])) for i in set().union(*counts)}

    def rank(group):
        # Removing a shared parent may also free pages unique to descendants.
        freed = sum(pages for i in group for other, pages in by_owner[i] if other <= group)
        useful = min(needed, freed) if needed is not None else freed
        return sum(losses[i] for i in group) / useful, len(group), -useful

    return tuple(keys[i] for i in sorted(min(counts, key=rank)))
