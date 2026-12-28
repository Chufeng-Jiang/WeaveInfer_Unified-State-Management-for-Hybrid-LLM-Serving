"""CPU checks for decisions, execution and exported 3.3 telemetry."""
import json
from dataclasses import replace
from time import monotonic

import pytest
from conftest import TinyAdapter

from flexengine.engine.config import EngineConfig
from flexengine.engine.runtime import Engine
from flexengine.engine.scheduler.cost import CostEstimate
from flexengine.engine.scheduler.state import Request, State
from flexengine.research.experiments.compare_versions import WINDOW, mixed_workload
from flexengine.serving.cli.server import apply_args, build_parser


def streams(n):
    now = monotonic()
    return [Request(f"d{i}", [1], 6, generated_ids=[2], cached_tokens=1, last_token_at=now) for i in range(n)]


@pytest.mark.parametrize("count,expected", [(0, 1024), (1, 256), (2, 128), (4, 64)])
def test_chunks_track_decode_pressure_and_respect_shared_budget(conf, count, expected):
    conf = replace(conf, scheduler_policy="state_aware", prefill_chunk_size=1024, max_num_batched_tokens=1024,
                   max_model_len=2048, kv_num_blocks=512, itl_slo_ms=10_000)
    scheduler = Engine(conf, TinyAdapter()).scheduler
    candidates = streams(count) + [Request("f", [1] * 1500, 8)]
    plan = scheduler.plan(candidates)
    assert len(plan[-1].input_ids) == expected
    assert sum(len(c.input_ids) for c in plan) <= conf.max_num_batched_tokens
    assert scheduler.cache.used_blocks == 0


def test_p95_uncertainty_and_starvation_guard(conf, monkeypatch):
    scheduler = Engine(replace(conf, scheduler_policy="state_aware", itl_slo_ms=1000), TinyAdapter()).scheduler
    candidates = streams(1) + [Request("f", [1] * 32, 8)]
    monkeypatch.setattr(scheduler.cost, "estimate", lambda *x: CostEstimate(500, 970, 0))
    for _ in range(7):
        assert [c.request_id for c in scheduler.plan(candidates)] == ["d0"]
    assert [c.request_id for c in scheduler.plan(candidates)] == ["d0", "f"]
    assert scheduler.stats()["deadline_deferrals"] == 7
    assert scheduler.stats()["fairness_steps"] == 1
    monkeypatch.setattr(scheduler.cost, "estimate", lambda *x: CostEstimate(500, 970, 1))
    assert len(scheduler.plan(candidates)) == 2


def test_auto_policy_changes_admission_and_pressure_ordering(conf):
    runtime = Engine(replace(conf, scheduler_policy="auto", policy_window=1, policy_min_dwell=1), TinyAdapter())
    scheduler = runtime.scheduler
    first, second = (Request("first", [1] * 24, 3), Request("later", [2], 3))
    pair = [first, second]
    scheduler.begin_step([], pair)
    assert scheduler.mode == "fcfs" and scheduler.waiting_candidate(pair) is first
    runtime.cache.reserve("busy", 72)
    scheduler.begin_step([], pair)
    assert scheduler.mode == "memory_aware" and scheduler.waiting_candidate(pair) is second
    assert scheduler.plan(pair)[0].request_id == "later"
    runtime.cache.free_request("busy")
    scheduler.record_admission(True)
    scheduler.begin_step([], pair)
    assert scheduler.mode == "state_aware"
    first.arrived -= 1.5
    assert scheduler.waiting_candidate(pair) is first
    second.arrived -= 3
    scheduler.begin_step([], pair)
    assert scheduler.mode == "slo_aware" and scheduler.waiting_candidate(pair) is second
    scheduler.cost.fallback = True
    scheduler.begin_step([], pair)
    assert scheduler.mode == "decode_first" and scheduler.waiting_candidate(pair) is first


@pytest.mark.parametrize("policy", ["auto", "memory_aware", "state_aware"])
def test_end_to_end_dynamic_config_and_trace(tmp_path, conf, policy, monkeypatch):
    for key in ["SCHEDULER_POLICY", "POLICY_WINDOW", "POLICY_MIN_DWELL", "TTFT_SLO_MS", "ITL_SLO_MS"]:
        monkeypatch.setenv(f"FLEX_{key}", "")
    args = build_parser().parse_args(["--policy", policy, "--policy-window", "2", "--policy-min-dwell", "1",
                                     "--ttft-slo-ms", "1200", "--itl-slo-ms", "150"])
    apply_args(args)
    cli = EngineConfig.from_env()
    assert (cli.scheduler_policy, cli.policy_window, cli.policy_min_dwell) == (policy, 2, 1)
    assert (cli.ttft_slo_ms, cli.itl_slo_ms) == (1200, 150)
    runtime = Engine(replace(conf, scheduler_policy=policy, policy_window=2, policy_min_dwell=1,
                             trace_dir=str(tmp_path), trace_steps=True), TinyAdapter())
    jobs = [runtime.submit(prompt, max_tokens=6) for prompt in ["a", "ab", "abcd", "efgh" * 4]]
    for _ in range(80):
        if not runtime.all_requests:
            break
        assert runtime.step(), runtime.fault
    assert all(r.state == State.FINISHED and len(r.generated_ids) == 6 for r in jobs)
    assert not runtime.cache.used_blocks
    steps = [json.loads(line) for line in (tmp_path / "steps.jsonl").read_text().splitlines()]
    for s in steps:
        assert s["cost_model"]["version"] == 2
        assert 0 < s["model_ms"] <= s["executor_wall_ms"]
        assert 0 < s["predicted_p50_ms"] <= s["predicted_ms"]
        assert 0 <= s["prediction_confidence"] <= 1
        assert sum(s["prefill_chunks"]) == s["prefill_tokens"]
        assert max(s["prefill_chunks"], default=0) <= s["scheduler"]["chunk_cap"]
    assert runtime.snapshot()["scheduler"] == steps[-1]["scheduler"]
    if policy == "auto":
        assert steps[-1]["scheduler"]["switches"] > 0
        assert sum(steps[-1]["scheduler"]["policy_steps"].values()) == len(steps)
    restored = Engine(replace(runtime.config, trace_dir="", cost_profile=str(tmp_path)), runtime.adapter)
    for s in steps:
        features = (s["prefill_tokens"], s["decode_tokens"], s["context_tokens"], s["batch_size"])
        assert restored.cost.estimate(*features) == pytest.approx(runtime.cost.estimate(*features))
    restored.stop()
    runtime.stop()


def test_version_comparison_trace_has_fixed_arrivals_and_mixed_prefixes():
    rows = mixed_workload()
    assert len(rows) == 24 and rows == mixed_workload()
    assert len({r["seed"] for r in rows}) == len(rows)
    assert sum(r["slo_class"] == "long" for r in rows) == 12
    assert sum(r["prompt"].startswith("Independent") for r in rows) == 8
    arrivals = [r["arrival_offset_ns"] for r in rows]
    assert arrivals == sorted(arrivals) and max(arrivals) < WINDOW * 1e9

    burst = mixed_workload(1500)
    assert burst[6]["arrival_offset_ns"] == 1_500_000_000
    assert [r["prompt"] for r in burst] == [r["prompt"] for r in rows]
    with pytest.raises(ValueError, match="burst period"):
        mixed_workload(900)


@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("after_first_token", [False, True])
def test_overdue_replay_drains_short_work_before_refilling(conf, fallback, after_first_token):
    runtime = Engine(replace(conf, scheduler_policy="auto", kv_num_blocks=16), TinyAdapter())
    try:
        runtime.cost.fallback = fallback
        long = runtime.submit("a" * 60, max_tokens=2)
        if after_first_token:
            for _ in range(8):
                assert runtime.step()
            assert len(long.generated_ids) == 1
            long.last_token_at -= 3
        short = runtime.submit("x", max_tokens=3)
        runtime._admit()
        runtime.cache.reserve(short.request_id, 1)
        runtime._preempt(long)
        long.arrived -= 3
        newcomers = [runtime.submit("z", max_tokens=2) for _ in range(3)]
        assert runtime.step()
        assert all(r.state == State.WAITING for r in newcomers)
        assert long.state == State.PREEMPTED
        for _ in range(30):
            if not runtime.all_requests:
                break
            assert runtime.step(), runtime.fault
            if long.state == State.RUNNING and len(long.generated_ids) == int(after_first_token):
                assert all(r.state == State.WAITING for r in newcomers)
        assert long.preemptions == 1 and long.token_times[int(after_first_token)] < newcomers[0].first_scheduled_at
        assert all(r.state == State.FINISHED for r in [long, short, *newcomers])
        assert not runtime.cache.used_blocks
    finally:
        runtime.stop()


def test_graph_padding_cannot_strand_an_oversized_request(conf):
    runtime = Engine(conf, TinyAdapter())
    try:
        runtime.cache.reserve("graph", 8 * conf.kv_block_size)
        runtime.graph_scratch_blocks = list(runtime.cache.tables["graph"])
        with pytest.raises(ValueError, match="CUDA Graph reservation"):
            runtime.submit("x" * 52, max_tokens=2)
        assert not runtime.waiting
        runtime.submit("x" * 47, max_tokens=2)
    finally:
        runtime.stop()
