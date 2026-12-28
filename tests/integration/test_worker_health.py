"""CPU-only fault boundaries, including failures outside the model forward."""

from dataclasses import replace

import pytest
from conftest import TinyAdapter
from fastapi.testclient import TestClient

from flexengine.core.errors import UnavailableError
from flexengine.core.request import State
from flexengine.engine.runtime import Engine
from flexengine.serving.api.server import create_app


@pytest.mark.parametrize("target", ["steps", "requests"])
def test_trace_sink_failure_disables_recording_but_keeps_serving(conf, monkeypatch, target):
    config = replace(conf, trace_steps=True)
    engine = Engine(config, TinyAdapter())
    failures = []

    def fail(name, item):
        if name == target:
            failures.append(name)
            raise OSError(28, "simulated full disk")

    monkeypatch.setattr(engine.trace, "write", fail)
    with TestClient(create_app(config, engine)) as client:
        for _ in range(2):
            response = client.post("/v1/completions", json={"prompt": "test", "max_tokens": 3})
            assert response.status_code == 200
            assert response.json()["usage"]["completion_tokens"] == 3
        assert failures == [target]
        assert engine.ready and not engine.fault
        assert client.get("/readyz").status_code == 200
        assert "simulated full disk" in client.get("/healthz").json()["trace_error"]
        assert not engine.all_requests
        assert not engine.cache.used_blocks


@pytest.mark.parametrize("release_failure", [False, True])
def test_fatal_worker_error_drains_running_and_queued(conf, monkeypatch, release_failure):
    config = replace(conf, max_num_seqs=1)
    engine = Engine(config, TinyAdapter())
    active = engine.submit("first", max_tokens=4)
    queued = engine.submit("second", max_tokens=4)
    assert engine.step()
    assert active.state == State.RUNNING and queued.state == State.WAITING

    def fail():
        raise RuntimeError("outside forward")

    release = engine._release

    def broken_release(key):
        release(key)
        if key == active.request_id:
            raise ValueError("cleanup failed")

    monkeypatch.setattr(engine, "step", fail)
    if release_failure:
        monkeypatch.setattr(engine, "_release", broken_release)
    with TestClient(create_app(config, engine)) as client:
        engine.worker.join(timeout=2)
        assert not engine.ready and "outside forward" in engine.fault
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 503
        assert client.post("/v1/completions", json={"prompt": "new", "max_tokens": 3}).status_code == 503
        assert not engine.all_requests and not engine.waiting and not engine.running
        assert not engine.cache.used_blocks
        for req in (active, queued):
            assert req.state is State.FAILED
            assert [ev.kind for ev in req.events.queue].count("error") == 1
        with pytest.raises(UnavailableError):
            engine.start()


def test_stopped_worker_is_not_ready_even_without_fault(engine):
    engine.start()
    assert engine.ready
    engine.stop()
    assert not engine.ready and engine.fault is None
    with pytest.raises(UnavailableError):
        engine.submit("test", max_tokens=1)
