"""Coverage for the unified benchmark commands and shared run lifecycle."""
import subprocess
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from weaveinfer.benchmarks import cli, state
from weaveinfer.benchmarks.config import Plan
from weaveinfer.research.experiments import artifacts
from weaveinfer.serving.cli import COMMANDS


@pytest.mark.parametrize("command", ["capacity", "decode", "compare-capacity", "compare-serving"])
def test_tools_accept_explicit_args_without_cuda(command, capsys):
    with pytest.raises(SystemExit) as done:
        cli.main([command, "--help"])
    assert done.value.code == 0
    assert "--output" in capsys.readouterr().out


def test_retired_experiment_commands():
    assert "benchmark" in COMMANDS
    assert not any("proposal" in k or "warm-benchmarks" in k for k in COMMANDS)


@pytest.fixture
def plan():
    return Plan.load(Path("benchmarks/configs/phase1.json"))


def test_matrix_identity_and_matched_seeds(plan):
    grid = {}
    for engine in plan.engines:
        grid[engine] = [(case.model, case.input_length, case.output_length, case.concurrency, seed)
                        for tag in plan.models for case, seed in plan.matrix(tag, engine)]
    assert len(set(map(tuple, grid.values()))) == 1
    assert len(set(grid["weaveinfer"])) * len(grid) == plan.size
    assert replace(plan, seed=plan.seed + 1).fingerprint != plan.fingerprint


def test_duplicate_model_aliases_fail(plan):
    with pytest.raises(ValueError, match="uniquely"):
        replace(plan, models={**plan.models, "copy": next(iter(plan.models.values()))})


@pytest.mark.parametrize("field", ["seed", "requests", "warmup"])
def test_changed_inputs_do_not_resume(plan, tmp_path, field):
    root = tmp_path / "run"
    state.freeze(root, plan, {"source": None})
    path = root / "manifest.json"
    assert not path.with_suffix(".tmp").exists()
    assert state.load(root, resume=True)[0].fingerprint == plan.fingerprint
    data = state.obj(path)
    data["plan"][field] += 1
    state.atomic(path, data)
    with pytest.raises(ValueError, match="changed benchmark manifest"):
        state.load(root, resume=True)


def test_server_cleanup_after_readiness_failure(tmp_path, monkeypatch):
    process = Mock()
    process.poll.return_value = None
    monkeypatch.setattr(artifacts.subprocess, "Popen", Mock(return_value=process))
    server = artifacts.running_server(["test"], log_path=tmp_path / "server.log", timeout=0)
    with pytest.raises(TimeoutError), server:
        pytest.fail("unready server was used")
    process.terminate.assert_called_once()
    process.wait.assert_called_once()


def test_server_cleanup_after_timeout():
    process = Mock()
    process.poll.return_value = None
    process.wait.side_effect = [subprocess.TimeoutExpired("test", 1), 0]
    artifacts.stop_process(process, timeout=1)
    process.kill.assert_called_once()
    assert process.wait.call_count == 2
