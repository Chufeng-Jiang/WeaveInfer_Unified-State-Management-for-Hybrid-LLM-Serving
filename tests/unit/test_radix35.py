"""Check radix invariants against a token oracle and the live page allocator."""
from itertools import permutations
from random import Random
from types import SimpleNamespace

import pytest

from flexengine.engine.kv_cache.allocator import CacheLayout, PagedKVCache
from flexengine.engine.kv_cache.radix import RadixTree, eviction_group, utility


def _matches(tree, tokens):
    return [key for key, _ in tree.matches(tokens)]


def test_split_at_unaligned_branch_and_merge_after_pruning():
    a = (0, 7, 3, 1)
    b = (0, 7, 3, 2)
    c = (0, 7)
    # Exercise insertions before, between and after existing descendants.
    for keys in permutations((a, b, c)):
        tree = RadixTree(block_size=2)
        for key in keys:
            tree.insert(key, str(key))
        assert tree.stats() == {"nodes": 5, "entries": 3, "logical_tokens": 10,
                                "edge_tokens": 5, "shared_prefix_tokens": 5}
        assert _matches(tree, [*a, 0]) == [a, c]
        assert _matches(tree, b) == [c]  # never restore the last prompt token
        assert _matches(tree, [0, 7, 3, 9, 0]) == [c]
        assert _matches(tree, [1, 7, 3, 1, 0]) == []
        assert _matches(tree, c) == []
        assert _matches(tree, []) == []
        assert tree.remove(c) == str(c)
        assert tree.stats()["nodes"] == 4
        assert tree.remove(a) == str(a)
        assert tree.stats()["nodes"] == 2
        assert tree.stats()["edge_tokens"] == len(b)
        assert list(tree.matches([*b, 0])) == [(b, str(b))]
        tree.remove(b)
        assert tree.stats() == RadixTree().stats()


def test_duplicate_and_missing_keys_leave_existing_terminal_intact():
    key = (1, 2, 3, 4)
    tree = RadixTree(2)
    snapshot = object()
    tree.insert(key, snapshot)
    for invalid in ((), (1,), key):
        with pytest.raises(ValueError):
            tree.insert(invalid, "invalid")
    for missing in ((), (1, 2), (1, 2, 3, 5), (1, 2, 3, 4, 5)):
        with pytest.raises(KeyError):
            tree.remove(missing)
    assert list(tree.matches((*key, 7))) == [(key, snapshot)]
    tree.clear()
    assert not tree
    assert not list(tree.matches((*key, 7)))


def test_mixed_mutations_match_brute_force_token_oracle():
    rng = Random(423)
    entries = {}
    tree = RadixTree()
    for i in range(400):
        key = tuple(rng.randrange(4) for _ in range(rng.randint(1, 16)))
        if entries and rng.random() < 0.38:
            victim = rng.choice(list(entries))
            assert tree.remove(victim) == entries.pop(victim)
        elif key not in entries:
            tree.insert(key, i)
            entries[key] = i
        probe = rng.choice([key, *entries]) + (0,)
        matches = [(k, v) for k, v in entries.items() if len(k) < len(probe) and probe[:len(k)] == k]
        assert list(tree.matches(probe)) == sorted(matches, key=lambda kv: -len(kv[0]))
        stats = tree.stats()
        assert len(tree) == len(entries)
        assert stats["nodes"] <= max(1, 2 * len(entries))
        assert stats["logical_tokens"] == sum(map(len, entries))
        assert stats["edge_tokens"] == len({k[:n] for k in entries for n in range(1, len(k) + 1)})


def test_deep_nested_checkpoints_do_not_depend_on_recursion_limit():
    tree = RadixTree()
    path = (1,) * 1100
    for i in range(1, len(path) + 1):
        tree.insert(path[:i], i)
    assert len(list(tree.matches(path))) == len(path) - 1
    assert tree.remove(path) == len(path)
    assert next(tree.matches(path))[1] == len(path) - 1


def test_utility_charges_fair_kv_share_and_discounts_age_and_deadline():
    params = {"reuse": 0.75, "replay_ms": 20, "restore_ms": 4, "save_ms": 2,
              "blocks": (0, 1), "retained_refs": [1, 2], "page_bytes": 100, "state_bytes": 50}
    assert utility(**params) == pytest.approx(10 / 200)
    assert utility(**params, age_s=60) == pytest.approx(4 / 200)
    assert utility(**params, slack_ms=2) == pytest.approx(4 / 200)
    assert utility(**params, slack_ms=-0.5) == pytest.approx(-2 / 200)
    assert utility(**{**params, "restore_ms": 12, "state_bytes": 0}) == pytest.approx(4 / 150)
    assert utility(**{**params, "retained_refs": [0, 1]}, incoming=True) == pytest.approx(10 / 200)
    assert utility(**{**params, "reuse": 0.0}) < 0
    assert utility(**{**params, "restore_ms": 21}) < 0
    with pytest.raises(ValueError):
        utility(**{**params, "half_life_s": 0})


def test_reclaim_nested_owners_preserves_live_pages_and_counts_unique_pages():
    cache = PagedKVCache(CacheLayout(1, 4, 1, 1, 1))
    cache.reserve("live", 4)
    entries = {(1,): SimpleNamespace(blocks=(0,)), (1, 2): SimpleNamespace(blocks=(0, 1)),
               (1, 2, 3): SimpleNamespace(blocks=(0, 1, 2)), (4,): SimpleNamespace(blocks=(3,))}
    for entry in entries.values():
        for b in entry.blocks:
            cache.retain_block(b)
    cache.rollback_growth("live", 1)
    cache.assert_invariants()
    losses = {(1, 2): 0.1, (1, 2, 3): 1, (4,): 0.9}

    def victims(needed):
        # Scoring (1,) would fail; its only page is in use.
        return eviction_group(entries, cache.refs, cache.retained_refs, losses.__getitem__, needed=needed)

    assert victims(0) == ()
    assert victims(1) == ((4,),)
    assert victims(2) == ((1, 2), (1, 2, 3))
    for key in victims(2):
        for b in entries.pop(key).blocks:
            cache.release_block(b)
    assert cache.free_blocks == 2
    assert cache.refs[0] == 2
    assert cache.tables["live"] == [0]
    assert victims(10) == ((4,),)
    cache.assert_invariants()


def test_joint_release_requires_all_retained_owners():
    entries = {(1,): SimpleNamespace(blocks=(0,)), (2,): SimpleNamespace(blocks=(0,))}
    assert eviction_group(entries, [2], [2], len) == ((1,), (2,))
    assert eviction_group(entries, [3], [2], len) == ()  # active request
    assert eviction_group(entries, [3], [3], len) == ()  # another retained owner
