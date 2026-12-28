"""Exercise the worker's KV/linear-state transactions synchronously on CPU."""
from dataclasses import replace

import pytest
import torch
from conftest import TinyAdapter

from flexengine.engine.runtime import BusyError, Engine
from flexengine.engine.scheduler.state import State


class HybridAdapter(TinyAdapter):
    """Keep the last two IDs and a running token sum in the real state pool."""

    hybrid = True
    failure = None

    def __init__(self):
        super().__init__()
        self.config.layer_types = ["full_attention", "linear_attention", "full_attention"]
        self.config.linear_num_key_heads = self.config.linear_num_value_heads = 1
        self.config.linear_key_head_dim = self.config.linear_value_head_dim = 1
        self.config.linear_conv_kernel_dim = 2

    def forward(self, chunks, cache):
        logits = super().forward(chunks, cache)
        for chunk, row in zip(chunks, logits, strict=True):
            state = cache.recurrent[chunk.request_id]
            assert state.has_previous_state(1) == bool(chunk.start)
            total = 0
            if chunk.start:
                # KV and the private linear state must cover exactly the same prefix.
                keys, _ = cache.materialize(0, chunk.request_id, chunk.start)
                total = state.get_recurrent_state(1).item()
                assert total == keys[:, 0, 0].sum().item()
                tail = keys[-2:, 0, 0]
                assert torch.equal(state.get_conv_state(1)[0, 0, -len(tail):], tail)
            ids = torch.tensor(chunk.input_ids, dtype=torch.float32)
            total += sum(chunk.input_ids)
            state.update_conv_state(ids.expand(1, 3, -1), 1)
            state.update_recurrent_state(torch.full((1, 1, 1, 1), float(total)), 1)
            row.fill_(-100)
            row[1 + int(total) % 25] = 10
        if self.failure:
            raise self.failure("injected after in-place writes")
        return logits


def _assert_empty(engine):
    engine.hybrid_state.assert_invariants()
    stats = engine.snapshot()
    state = stats["hybrid_state"]
    assert stats["waiting"] == stats["running"] == stats["cache_used_blocks"] == 0
    assert state["active"] == state["leases"] == state["snapshots"] == state["pending"] == 0
    assert state["free"] == state["capacity"]
    assert not engine.all_requests


@pytest.fixture
def make_engine(conf):
    engines = []

    def build(**kwargs):
        options = {
            "prefix_cache": True, "checkpoint_policy": "fixed", "checkpoint_slots": 2,
            "prefill_chunk_size": 4, "checkpoint_interval": 4, "scheduler_policy": "state_aware",
            "hybrid_state_backend": "pool", "hybrid_state_slots": 2,
        }
        engine = Engine(replace(conf, **(options | kwargs)), HybridAdapter())
        engines.append(engine)
        return engine

    yield build
    for engine in engines:
        engine.stop()
        _assert_empty(engine)


def _finish(engine, *requests):
    for _ in range(80):
        if all(r.state == State.FINISHED for r in requests):
            return
        assert engine.step(), engine.fault
        engine.hybrid_state.assert_invariants()
        assert not engine.hybrid_state.pending
    pytest.fail(f"no progress: {engine.snapshot()}")


@pytest.mark.parametrize("policy", ["fixed", "adaptive"])
def test_checkpoint_forks_reuse_complete_pages_and_match_cold_decode(make_engine, policy):
    engine = make_engine(checkpoint_policy=policy, prefill_chunk_size=8 if policy == "fixed" else 4)
    # Keep the adaptive gain test deterministic regardless of host load.
    engine.cost.replay_ms = lambda tokens, chunk: 10.0 * tokens
    _finish(engine, engine.submit("abcdefgh", max_tokens=1))
    snapshots = engine.checkpoints
    if policy == "adaptive":
        assert snapshots.skipped == 2 and not snapshots.entries
        _finish(engine, engine.submit("abcdefgh", max_tokens=1))
    assert snapshots.insertions == len(snapshots.entries) == 2
    branches = [engine.submit(prompt, max_tokens=4) for prompt in ("abcdefghZ", "abcdX")]
    _finish(engine, *branches)
    assert [r.saved_prefill_tokens for r in branches] == [8, 4]
    assert engine.snapshot()["prefix_saved_tokens"] == 12
    assert snapshots.hits == 2
    assert snapshots.copied_bytes == 4 * engine.hybrid_state.bytes_per_slot
    assert snapshots.match(branches[0].prompt_ids[:8]) == 4  # recompute the last prompt token
    baseline = make_engine(prefix_cache=False)
    for branch, prompt in zip(branches, ("abcdefghZ", "abcdX"), strict=True):
        cold = baseline.submit(prompt, max_tokens=4)
        _finish(baseline, cold)
        assert branch.generated_ids == cold.generated_ids


def test_adaptive_skips_unprofitable_copy_or_restore(make_engine):
    engine = make_engine(checkpoint_policy="adaptive")
    engine.cost.replay_ms = lambda tokens, chunk: 1.0
    engine.cost.save_ms = 10.0
    for _ in range(2):
        _finish(engine, engine.submit("abcdX", max_tokens=1))
    assert not engine.checkpoints.entries
    engine.cost.save_ms = 0.1
    _finish(engine, engine.submit("abcdX", max_tokens=1))
    assert len(engine.checkpoints.entries) == 1
    engine.cost.restore_ms = 2.0
    branch = engine.submit("abcdY", max_tokens=1)
    _finish(engine, branch)
    assert not branch.prefix_cache_hit and engine.checkpoints.hits == 0


def test_active_limit_and_cancellation_preserve_reusable_snapshot(make_engine):
    engine = make_engine(hybrid_state_slots=1, checkpoint_slots=1)
    first = engine.submit("abcdA", max_tokens=3)
    assert engine.step()
    queued = engine.submit("abcdB", max_tokens=3)
    assert engine.step()
    assert first.generated_ids and queued.state == State.WAITING
    assert engine.hybrid_state.stats()["active"] == engine.hybrid_state.stats()["snapshots"] == 1
    assert engine.cancel(queued.request_id) and not engine.cancel(queued.request_id)
    assert engine.cancel(first.request_id) and not engine.cancel(first.request_id)
    assert first.state == queued.state == State.CANCELLED
    assert not engine.cache.recurrent and engine.cache.used_blocks == 1
    branch = engine.submit("abcdC", max_tokens=3)
    _finish(engine, branch)
    assert branch.saved_prefill_tokens == 4
    assert engine.hybrid_state.stats()["duplicate_releases"] == 0


def test_kv_pressure_reclaims_snapshots_before_preempting(make_engine):
    engine = make_engine(kv_num_blocks=3, max_model_len=12, checkpoint_slots=4)
    _finish(engine, engine.submit("abcdefgh", max_tokens=1))
    assert engine.cache.free_blocks == 1
    req = engine.submit("12345678", max_tokens=3)
    _finish(engine, req)
    assert engine.checkpoints.evictions >= 2
    assert req.preemptions == 0


@pytest.mark.parametrize("prefix_cache", [False, True])
def test_decode_oom_discards_modified_state_and_replays_once(make_engine, prefix_cache):
    engine = make_engine(prefix_cache=prefix_cache)
    req = engine.submit("abcdZ", max_tokens=5)
    assert engine.step() and engine.step()
    assert len(req.generated_ids) == 1
    engine.adapter.failure = torch.OutOfMemoryError
    assert not engine.step()
    assert not engine.fault and req.state == State.PREEMPTED
    assert req.recovery_attempts == req.preemptions == engine.hybrid_state.aborts == 1
    assert not engine.hybrid_state.pending and not engine.cache.recurrent
    assert len(req.generated_ids) == 1
    engine.adapter.failure = None
    _finish(engine, req)
    assert req.saved_prefill_tokens == (4 if prefix_cache else 0)
    baseline = make_engine(prefix_cache=False)
    cold = baseline.submit("abcdZ", max_tokens=5)
    _finish(baseline, cold)
    assert req.generated_ids == cold.generated_ids
    events = [req.events.get_nowait() for _ in range(req.events.qsize())]
    assert [event.token_id for event in events if event.kind == "token"] == cold.generated_ids
    assert events[-1].kind == "done"


@pytest.mark.parametrize("failure", [RuntimeError, torch.OutOfMemoryError])
def test_fatal_forward_releases_active_queued_and_snapshot_resources(make_engine, failure):
    engine = make_engine()
    active = [engine.submit(prompt, max_tokens=3) for prompt in ("abcde", "lmnop")]
    assert engine.step()
    assert engine.hybrid_state.stats()["snapshots"] == 2
    queued = engine.submit("qrst", max_tokens=2)
    engine.adapter.failure = failure
    if failure is torch.OutOfMemoryError:
        assert not engine.step() and not engine.fault
        assert all(r.recovery_attempts == 1 for r in active)
    assert not engine.step()
    assert "injected after in-place writes" in engine.fault
    for req in [*active, queued]:
        assert req.state == State.FAILED and req.error == engine.fault
        assert req.events.get_nowait().kind == "error"
    _assert_empty(engine)
    with pytest.raises(BusyError):
        engine.submit("more", max_tokens=1)


def test_memory_budget_counts_both_live_and_checkpoint_storage(make_engine):
    # Each 4-token KV page uses 256 bytes. The last 256 bytes can hold two
    # 28-byte active slots, but cannot fit ten additional state snapshots.
    make_engine(kv_num_blocks=4095, hybrid_cache_budget_mib=1, prefix_cache=False)
    with pytest.raises(ValueError, match="budget"):
        make_engine(kv_num_blocks=4095, hybrid_cache_budget_mib=1, checkpoint_slots=10)


def test_kv_preemption_during_decode_reconstructs_both_histories(make_engine):
    # Each request needs two pages to finish. They initially fit together.
    engine = make_engine(kv_num_blocks=3, max_model_len=12)
    prompts = ("abc", "def")
    requests = [engine.submit(p, max_tokens=5) for p in prompts]
    assert engine.step() and all(r.generated_ids for r in requests)
    _finish(engine, *requests)
    assert sum(r.preemptions for r in requests) >= 1
    baseline = make_engine(prefix_cache=False)
    for prompt, req in zip(prompts, requests, strict=True):
        cold = baseline.submit(prompt, max_tokens=5)
        _finish(baseline, cold)
        assert req.generated_ids == cold.generated_ids


def test_adaptive_protects_active_decode_deadline(make_engine):
    # Give the scheduler enough batch space for both requests and a profitable
    # snapshot, but the copy itself would exceed the decoder's remaining slack.
    engine = make_engine(checkpoint_policy="adaptive", scheduler_policy="fcfs", itl_slo_ms=1000)
    engine.cost.replay_ms = lambda tokens, chunk: 10_000.0
    engine.cost.save_ms = 2_000.0
    _finish(engine, engine.submit("abcdX", max_tokens=1))
    decoding = engine.submit("a", max_tokens=5)
    assert engine.step() and decoding.generated_ids
    repeated = engine.submit("abcdY", max_tokens=1)
    _finish(engine, repeated)
    assert not engine.checkpoints.entries
    assert engine.checkpoints.deadline_skips == 1
    _finish(engine, decoding)


def test_oom_after_sampling_never_retries_a_partially_published_batch(make_engine, monkeypatch):
    engine = make_engine()
    req = engine.submit("abcd", max_tokens=3)

    def fail_decode(*args, **kwargs):
        raise torch.OutOfMemoryError("injected after sampling")

    monkeypatch.setattr(engine.tokenizer, "decode", fail_decode)
    assert not engine.step()
    assert len(req.generated_ids) == 1
    assert req.state == State.FAILED and req.recovery_attempts == 0
    assert req.events.get_nowait().kind == "error"
    _assert_empty(engine)
