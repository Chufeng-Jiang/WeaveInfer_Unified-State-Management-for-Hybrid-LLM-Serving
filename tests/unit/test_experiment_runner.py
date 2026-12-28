"""Exercise both experiment entry points without starting a GPU server."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from weaveinfer.research.experiments import artifacts, runner
from weaveinfer.research.experiments.matrix import RunSpec, load_matrix


def _arg(command, name):
    return command[command.index(name) + 1]


@pytest.fixture
def fake_service(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    popen = Mock(return_value=process)
    get = Mock(return_value=Mock(status_code=200, json=lambda: {"status": "ok"}))
    clients = []

    def measure(command, **kwargs):
        clients.append(command)
        directory = Path(_arg(command, "--output"))
        directory.mkdir(parents=True, exist_ok=True)
        summary = {"offered_requests": int(_arg(command, "--requests"))}
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "client_metadata.json").write_text("{}")
        (directory / "client_requests.jsonl").write_text("{}")

    monkeypatch.setattr(artifacts.httpx, "get", get)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner.subprocess, "run", measure)
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setenv("WEAVEINFER_BENCH_PORT", "8080")
    return popen, get, clients


def test_model_names_include_family_and_reject_matrix_aliases(tmp_path):
    matrix = tmp_path / "matrix.json"
    definition = {"name": "e1-{model}", "matrix": {"model": ["Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B"]}}
    matrix.write_text(json.dumps({"experiments": {"E1": definition}}))
    assert [s.name for s in load_matrix(matrix)] == ["e1-qwen3-4b", "e1-qwen3.5-4b"]
    definition["name"] = "e1-4b"
    matrix.write_text(json.dumps({"experiments": {"E1": definition}}))
    with pytest.raises(ValueError, match="unique"):
        load_matrix(matrix)


@pytest.mark.parametrize("warm", [False, True])
def test_entry_points_use_same_server_for_readiness_and_measurement(tmp_path, fake_service, warm):
    popen, get, clients = fake_service
    if warm:
        spec = runner.load_warm_matrix(Path("data/config/warm_benchmark_matrix.json"))[0]
        spec.update(model="Qwen/Qwen3.5-4B", measured_requests=2, prefill_chunk_size=64)
        runner.run_warm_spec(spec, tmp_path)
        runner.run_warm_spec(spec, tmp_path)
        assert _arg(clients[0], "--warmup-requests") == "20"
    else:
        formal = RunSpec("E3", "e3-budget-512", model="Qwen/Qwen3-8B", token_budget=512)
        runner.run_spec(formal, tmp_path, 1, 2, 32)
        runner.run_spec(formal, tmp_path, 1, 2, 32)
    assert popen.call_count == 1 and len(clients) == 1
    command = popen.call_args.args[0]
    assert _arg(command, "--prefill-chunk-size") == ("64" if warm else "512")
    assert _arg(command, "--model-revision") == runner.MODEL_REVISIONS[_arg(clients[0], "--model")]
    assert _arg(command, "--port") == "8080"
    assert get.call_args.args == ("http://127.0.0.1:8080/healthz",)
    assert _arg(clients[0], "--url") == "http://127.0.0.1:8080/v1/completions"
    popen.return_value.terminate.assert_called_once()


def test_failed_start_stops_child_and_never_marks_complete(tmp_path, fake_service, monkeypatch):
    popen, _, clients = fake_service
    ready = Mock(side_effect=TimeoutError("not ready"))
    monkeypatch.setattr(artifacts, "wait_ready", ready)
    with pytest.raises(TimeoutError):
        runner.run_spec(RunSpec("E1", "example"), tmp_path, 1, 2, 8)
    assert ready.call_args.kwargs["timeout"] > 0
    assert not clients and not list(tmp_path.rglob("COMPLETE.json"))
    popen.return_value.terminate.assert_called_once()


def test_resume_requires_matching_revision_settings_and_trace_contents(tmp_path, fake_service, monkeypatch):
    _, _, clients = fake_service
    spec = RunSpec("E1", "example")
    old = tmp_path / "E1/example/run-1"
    old.mkdir(parents=True)
    (old / "summary.json").write_text('{"legacy": true}')
    runner.run_spec(spec, tmp_path, 1, 2, 8)
    runner.run_spec(spec, tmp_path, 2, 2, 8)
    assert len(clients) == 2
    assert Path(_arg(clients[1], "--output")).name == "run-2"
    monkeypatch.setitem(runner.MODEL_REVISIONS, spec.model, "another-revision")
    runner.run_spec(spec, tmp_path, 1, 2, 8)
    spec = replace(spec, concurrency=3)
    runner.run_spec(spec, tmp_path, 1, 2, 8)
    trace = Path(_arg(clients[0], "--workload-trace"))
    payload = json.loads(trace.read_text())
    payload["requests"][0]["prompt"] = "replacement"
    trace.write_text(json.dumps(payload))
    runner.run_spec(spec, tmp_path, 1, 2, 8)
    assert len(clients) == 5
    assert len({Path(_arg(command, "--output")).parent for command in clients}) == 4
    assert json.loads((old / "summary.json").read_text()) == {"legacy": True}
    marker = Path(_arg(clients[-1], "--output")) / "COMPLETE.json"
    marker.write_text('{"run_id":"stale"}')
    runner.run_spec(spec, tmp_path, 1, 2, 8)
    assert len(clients) == 6
