"""The matrix runner must not silently relabel, skip or mix experiments."""
import json
from contextlib import contextmanager
from dataclasses import replace

import pytest

from flexengine.engine.config import EngineConfig
from flexengine.research.benchmark.production_workload import Case
from flexengine.research.experiments import suite
from flexengine.research.experiments.managed import command
from flexengine.serving.cli.server import apply_args, build_parser

CASE = Case("Qwen/Qwen3.5-4B", "flex4", 4, 128, 32, 50, "burst", "low")


def _cmd(tmp_path, case):
    return command(case, python="python", port=8080, log_dir=tmp_path, blocks=case.kv_blocks)


def test_server_selection_isolates_versions_and_config(tmp_path, monkeypatch):
    import os

    monkeypatch.setattr(os, "environ", {})
    legacy = _cmd(tmp_path, replace(CASE, engine="flex32"))
    assert "--cold-slots" not in legacy and "--no-cuda-graph" in legacy
    for item in (CASE, replace(CASE, model="Qwen/Qwen3-4B")):
        cmd = _cmd(tmp_path, item)
        apply_args(build_parser().parse_args(cmd[3:]))
        config = EngineConfig.from_env()
        assert config.max_model_len == 160
        assert config.cuda_graph and config.prefix_cache and config.max_num_seqs == 4
        if item == CASE:
            assert config.cold_slots == 4 and config.kv_num_blocks == 50
            assert "--hybrid-kernels" in cmd and "--packed-prefill" in cmd and config.packed_prefill
        else:
            assert "--cold-slots" not in cmd and config.kv_num_blocks == 58
    with pytest.raises(ValueError, match="cold"):
        EngineConfig(cold_slots=2)
    with pytest.raises(ValueError, match="cold"):
        EngineConfig(cold_slots=2, prefix_cache=True, hybrid_state_backend="reference")


@pytest.mark.parametrize(("eng", "flag"), [("vllm", "--kv-cache-memory-bytes"), ("sglang", "--max-total-tokens")])
def test_pressure_correctly_selects_external_capacity(tmp_path, eng, flag):
    capacities = []
    for pressure in ("low", "medium", "high"):
        cmd = _cmd(tmp_path, replace(CASE, engine=eng, pressure=pressure))
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        if pressure == "low":
            assert flag not in cmd
        else:
            capacities.append(int(cmd[cmd.index(flag) + 1]))
    assert capacities[0] > capacities[1]


def test_plan_revision_cannot_be_changed_or_under_sampled():
    entry = {**CASE.plan(), "requests": 1000, "repeats": 3, "smoke": False}
    assert suite._verify(CASE, entry, smoke=False)
    for key, value in (("revision", "other"), ("id", "../other"), ("kv_blocks", 3), ("smoke", True),
                       ("requests", 999), ("repeats", 1)):
        with pytest.raises(ValueError):
            suite._verify(CASE, {**entry, key: value}, smoke=False)


def test_restart_and_resume_preserve_completed_output(tmp_path, monkeypatch):
    entry = {**CASE.plan(), "requests": 1000, "repeats": 3, "smoke": False}
    plan = tmp_path / "plan"
    plan.write_text(json.dumps(entry))
    started = []

    @contextmanager
    def launch(case, folder, blocks, **kwargs):
        started.append(folder.name)
        folder.mkdir()
        yield "http://127.0.0.1:8080"

    def client(*, output, round_context, **kwargs):
        for i in range(1, 4):
            folder = output / f"r{i}"
            folder.mkdir(parents=True)
            with round_context(i, folder) as (url, trace):
                assert url.endswith("/v1/completions") and trace.parent.name == f"server-{i}"
        (output / "aggregate.json").write_text("{}")
        return {"output_tokens": 3000, "failures": 0, "completed": 3000, "output_tok_s": 55}

    monkeypatch.setattr(suite, "server", launch)
    monkeypatch.setattr(suite, "run_case", lambda case, **kwargs: client(**kwargs))
    args = [str(plan), "--output", str(tmp_path / "results")]
    assert suite.main(args) == 0
    assert suite.main([*args, "--resume"]) == 0
    assert started == ["server-1", "server-2", "server-3"]
    with pytest.raises(FileExistsError):
        suite.main([*args, "--resume", "--rate", "6"])
    next(tmp_path.rglob("aggregate.json")).write_text("corrupt")
    with pytest.raises(FileExistsError):
        suite.main([*args, "--resume"])
