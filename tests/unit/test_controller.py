import json

import pytest

from flexengine.engine.scheduler.controller import PolicyController


def _observe(controller, steps=1, **changes):
    load = {
        "running": 1, "waiting": 0, "decodes": 0, "kv_utilization": 0.2, "hit_rate": 0.0,
        "min_slack_ms": float("inf"), "itl_ms": 100.0, "fallback": False,
    }
    return [controller.update(**(load | changes)) for _ in range(steps)]


@pytest.mark.parametrize(("signals", "policy"), [
    ({"decodes": 1}, "fcfs"),
    ({"running": 2, "decodes": 2}, "fcfs"),
    ({"running": 2, "decodes": 2, "waiting": 1}, "decode_first"),
    ({"running": 4, "decodes": 4}, "decode_first"),
    ({"running": 5, "decodes": 4, "hit_rate": 0.8}, "state_aware"),
    ({"running": 4, "decodes": 4, "hit_rate": 0.8}, "decode_first"),
    ({"kv_utilization": 0.9, "hit_rate": 0.8}, "memory_aware"),
    ({"min_slack_ms": 5, "kv_utilization": 0.9}, "slo_aware"),
    ({"min_slack_ms": -1, "fallback": True}, "decode_first"),
])
def test_steady_load_and_precedence(signals, policy):
    controller = PolicyController()
    history = _observe(controller, 20, **signals)
    assert history[-10:] == [policy] * 10
    assert controller.stats()["switches"] == int(policy != "fcfs")


def test_sliding_window_ignores_isolated_spike_then_forgets_it():
    controller = PolicyController()
    _observe(controller, 8, kv_utilization=0.0)
    _observe(controller, kv_utilization=1.0, hit_rate=1.0)
    assert controller.stats()["window"]["kv_utilization"] == 1 / 8
    assert _observe(controller, 8, kv_utilization=0.0) == ["fcfs"] * 8
    assert controller.stats()["window"]["kv_utilization"] == 0
    assert controller.stats()["switches"] == 0


@pytest.mark.parametrize(("key", "high", "middle", "low", "policy"), [
    ("kv_utilization", 0.90, 0.80, 0.60, "memory_aware"),
    ("hit_rate", 0.60, 0.30, 0.10, "state_aware"),
    ("decodes", 3, 2, 1, "decode_first"),
])
def test_hysteresis_depends_on_current_policy(key, high, middle, low, policy):
    controller = PolicyController()
    def observe(value):
        signals = {key: value}
        if key == "decodes":
            signals["running"] = value
        return _observe(controller, 12, **signals)

    assert observe(middle) == ["fcfs"] * 12
    assert observe(high)[-1] == policy
    assert observe(middle) == [policy] * 12
    assert observe(low)[-1] == "fcfs"
    assert controller.stats()["switches"] == 2


def test_minimum_residence_and_immediate_fallback_and_deadline():
    controller = PolicyController(window_size=1, min_dwell=4)
    assert _observe(controller, 5, hit_rate=0.9) == ["fcfs"] * 4 + ["state_aware"]
    assert _observe(controller, kv_utilization=0.95) == ["state_aware"]
    assert controller.stats()["candidate"] == "memory_aware"
    assert controller.stats()["reason"] == "min_dwell"
    assert _observe(controller, min_slack_ms=9) == ["slo_aware"]
    assert _observe(controller, min_slack_ms=-1, fallback=True) == ["decode_first"]
    assert controller.stats()["reason"] == "cost_fallback"
    assert _observe(controller, 4, decodes=1) == ["decode_first"] * 3 + ["fcfs"]


def test_deadline_tracks_current_slack_with_separate_recovery_threshold():
    controller = PolicyController()
    assert _observe(controller, 8, min_slack_ms=20) == ["fcfs"] * 8
    assert _observe(controller, min_slack_ms=20, itl_ms=250) == ["slo_aware"]
    assert _observe(controller, 8, min_slack_ms=20) == ["slo_aware"] * 8
    assert _observe(controller, min_slack_ms=31) == ["fcfs"]


def test_statistics_are_json_snapshots_without_mutable_aliases():
    controller = PolicyController()
    before = controller.stats()
    json.dumps(before, allow_nan=False)
    _observe(controller, 10, fallback=True)
    _observe(controller, 8, running=0)
    after = controller.stats()
    assert before["policy_steps"]["decode_first"] == 0
    assert after["window"]["samples"] == 8
    assert after["policy_steps"]["decode_first"] == 10
    assert sum(after["policy_steps"].values()) == 18
    assert after["policy"] == "fcfs" and after["reason"] == "idle"
    assert json.loads(json.dumps(after, allow_nan=False)) == after


@pytest.mark.parametrize("bad", [{"window_size": 0}, {"min_dwell": -1}])
def test_invalid_window_and_residence(bad):
    with pytest.raises(ValueError):
        PolicyController(**bad)
