"""Physical KV pressure must reclaim idle prefix ownership before preemption."""
from dataclasses import replace

import pytest
from conftest import TinyAdapter

from flexengine.engine.runtime import Engine
from flexengine.engine.scheduler.state import State


@pytest.fixture
def small_pool(conf):
    cfg = replace(conf, prefix_cache=True, kv_num_blocks=4, kv_block_size=4,
                  max_model_len=16, max_num_batched_tokens=16)
    engine = Engine(cfg, TinyAdapter())
    yield engine
    engine.stop()
    engine.prefix_cache.evict(100)
    engine.cache.assert_invariants()
    assert engine.cache.used_blocks == 0


def complete(engine, prompt):
    request = engine.submit(prompt, max_tokens=1)
    assert engine.step()
    assert request.state is State.FINISHED
    engine.cache.assert_invariants()
    return request


def test_full_prefix_pool_can_serve_a_cold_request(small_pool):
    engine = small_pool
    complete(engine, "abcdefgh")
    complete(engine, "ijklmnop")
    assert engine.cache.free_blocks == 0

    cold = complete(engine, "qrst")

    assert not cold.prefix_cache_hit
    assert engine.cache.free_blocks == 1
    assert engine.snapshot()["prefix_evictions"] == 1
    if engine.metrics.registry is not None:
        assert engine.metrics.registry.get_sample_value("flex_prefix_cache_evictions_total") == 1
    assert complete(engine, "ijklmnopX").saved_prefill_tokens == 8


def test_reclaim_shared_prefix_tail_keeps_the_active_head(small_pool):
    engine = small_pool
    complete(engine, "abcdefgh")
    active = engine.submit("abcdX", max_tokens=3)
    assert engine.step()
    assert active.saved_prefill_tokens == 4
    head = engine.cache.tables[active.request_id][0]
    # Both the long and short prefix own the head along with the request.
    assert engine.cache.refs[head] == 3

    complete(engine, "ijklmnop")

    assert active.preemptions == 0
    assert engine.cache.refs[head] == 2
    assert engine.cache.retained_refs[head] == 1
    assert engine.cache.tables[active.request_id][0] == head
    assert engine.step()
    assert active.state is State.FINISHED


def test_pressure_skips_fully_pinned_entries_and_counts_physical_pages(small_pool):
    engine = small_pool
    complete(engine, "abcd")
    active = engine.submit("abcdX", max_tokens=4)
    assert engine.step()
    complete(engine, "ijkl")
    complete(engine, "ijklmnop")
    # The oldest entry is fully pinned. The other two share one idle
    # block, so releasing just the shorter prefix cannot free any pages.
    assert engine.cache.free_blocks == 0
    assert engine.prefix_cache.evict_for_capacity(3) == 2
    assert engine.cache.free_blocks == 2
    assert engine.prefix_cache.evict_for_capacity(3) == 0
    assert engine.prefix_cache.shared_blocks == 1
    assert engine.cache.refs[engine.cache.tables[active.request_id][0]] == 2
    engine.cache.assert_invariants()
