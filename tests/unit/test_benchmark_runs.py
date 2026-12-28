"""CPU-only fault and replay tests for the frozen benchmark command."""

import csv
import json
import string
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import httpx
import pytest

from weaveinfer import __version__
from weaveinfer.benchmarks import cli, runner, state
from weaveinfer.benchmarks.config import Plan
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.experiments.managed import command

MODEL = "Qwen/Qwen3.5-4B"
CONFIG = Path(__file__).resolve().parents[2] / "benchmarks/configs/phase1.json"


class Words:
    def get_vocab(self):
        return {"Ġ" + a + b: i for i, (a, b) in enumerate(product(string.ascii_lowercase, repeat=2))}

    def encode(self, text, *, add_special_tokens=False):
        return text.replace(".", " .").split()


@pytest.fixture
def run(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    snapshot = hub / ("models--" + MODEL.replace("/", "--")) / "snapshots" / MODEL_REVISIONS[MODEL]
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    conf = tmp_path / "input.json"
    state.atomic(
        conf,
        {
            "models": {"q": MODEL},
            "engines": {"weaveinfer": "installed", "vllm": "0.36.0"},
            "shapes": [[128, 1], [128, 2]],
            "concurrency": [1],
            "requests": 2,
            "warmup": 1,
        },
    )
    flags = ["--root", str(tmp_path), "--run-id", "offline"]
    control = {"requests": 0, "starts": 0, "fail_at": None}
    original = httpx.AsyncClient

    @contextmanager
    def fake(cap, folder, blocks, *, model_path, port, **kwargs):
        control["starts"] += 1
        folder.mkdir()
        if control.get("startup_failure"):
            raise RuntimeError("model load failed")
        cmd = command(cap, python="python", port=port, blocks=blocks, log_dir=folder, model_path=model_path)
        state.atomic(
            folder / "server.json",
            {
                "command": cmd,
                "engine": cap.engine,
                "startup_seconds": 1,
                "revision": MODEL_REVISIONS[MODEL],
                "version": kwargs["source_version"],
            },
        )
        trace = folder / "trace"
        index = 0
        is_weaveinfer = cap.engine == "weaveinfer"
        if is_weaveinfer:
            trace.mkdir()
            state.atomic(
                trace / "run_metadata.json",
                {
                    "config": {
                        "model": MODEL,
                        "model_revision": MODEL_REVISIONS[MODEL],
                        "max_num_seqs": 1,
                        "max_model_len": 130,
                        "dtype": "bfloat16",
                    }
                },
            )

        def respond(request):
            nonlocal index
            index += 1
            control["requests"] += 1
            if control["requests"] == control["fail_at"]:
                return httpx.Response(429, text="overloaded")
            frame = {"id": str(index), "choices": [{"text": "a", "finish_reason": "stop"}]}
            if is_weaveinfer:
                row = {
                    "request_id": str(index),
                    "state": "finished",
                    "prompt_tokens": 128,
                    "output_tokens": 1,
                    "finish_reason": "stop",
                    "error": None,
                    "itl_ms": [],
                    "prefix_cache_hit": False,
                    "effective_reused_tokens": 0,
                    "preemptions": 0,
                    "replayed_tokens": 0,
                }
                step = {
                    "step": index,
                    "request_ids": [str(index)],
                    "batch_size": 1,
                    "packed_prefill_steps": 0,
                    "grouped_prefill_steps": 0,
                    "chunk_graph_replays": 0,
                    "prefill_tokens": 128,
                    "decode_tokens": 0,
                    "new_tokens": 128,
                    "gpu_ms": 1,
                    "prefill_chunks": [128],
                    "cuda_graph_delta": {},
                }
                for name, item in [("requests", row), ("steps", step)]:
                    with (trace / (name + ".jsonl")).open("a") as f:
                        f.write(json.dumps(item) + "\n")
            else:
                frame["usage"] = {"prompt_tokens": 128, "completion_tokens": 1}
            return httpx.Response(200, text="data: " + json.dumps(frame) + "\n\ndata: [DONE]\n\n")

        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw)
        )
        yield "http://fixture.invalid"

    monkeypatch.setattr(runner, "server", fake)
    monkeypatch.setattr(runner, "wait_idle", lambda: None)
    monkeypatch.setattr(runner, "make_tokenizer", lambda *args: Words())

    def invoke(action, *args):
        launch = ["--config", str(conf), "--hub", str(hub)] if action == "run" else []
        return cli.main([action, *flags, *launch, *args])

    return tmp_path / "offline", control, invoke


def test_offline_plan_and_explicit_replay_dispatch(tmp_path, monkeypatch, capsys):
    import sys

    from weaveinfer.research.benchmark import runner as replay
    from weaveinfer.serving.cli import main

    monkeypatch.setattr(sys, "argv", ["weaveinfer"])
    main(["benchmark", "run", "--config", str(CONFIG), "--run-id", "plan", "--root", str(tmp_path), "--dry-run"])
    data = json.loads(capsys.readouterr().out)
    assert (data["cases"], data["requests"], data["versions"]["weaveinfer"]) == (252, 16128, __version__)
    assert not list(tmp_path.iterdir())
    received = []
    monkeypatch.setattr(replay, "main", received.extend)
    with pytest.raises(SystemExit) as error:
        main(["benchmark", "--requests", "2"])
    assert error.value.code == 2 and not received
    main(["benchmark", "replay", "--requests", "2"])
    assert received == ["--requests", "2"]
    with pytest.raises(SystemExit):
        cli.main(["resume", "--run-id", "../wrong"])


def test_partial_summary_retries_only_failed_case_and_joins_steps(run):
    root, ctrl, invoke = run
    ctrl["fail_at"] = 6
    assert invoke("run") == 1
    assert invoke("validate") == 1
    assert ctrl["starts"] == 2
    assert len(list(root.rglob("complete.json"))) == 3
    assert len(list(root.rglob("summary.json"))) == 4
    (root.parent / "input.json").write_text("changed after launch")
    assert invoke("resume") == invoke("resume") == 0
    assert ctrl["starts"] == 3 and ctrl["requests"] == 15
    assert invoke("validate") == invoke("report") == 0
    dest = root / "report"
    assert state.obj(dest / "audit.json")["completed_requests"] == 8
    with (dest / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["attempt"] for r in rows] == ["try01", "try02"]
    assert all(r["steps"] == "2" and r["excluded_warmup_steps"] == "1" for r in rows)
    html = (dest / "dashboard.html").read_text()
    assert "q/128/1/1/weaveinfer" in html and "q/128/2/1/vllm" in html
    assert "每组 2 条请求" in html and 'rowspan="3"' not in html
    file = next(root.rglob("complete.json")).parent / "r1/requests.jsonl"
    file.write_text(file.read_text() + "\n")
    for action in ["validate", "resume", "report"]:
        with pytest.raises(SystemExit):
            invoke(action)


def test_startup_failure_recovery_and_frozen_identity(run):
    root, ctrl, invoke = run
    ctrl["startup_failure"] = True
    assert invoke("run") == 1
    assert not list(root.rglob("complete.json"))
    ctrl["startup_failure"] = False
    assert invoke("resume", "--limit", "1") == 0
    assert invoke("validate") == 1
    assert invoke("resume") == invoke("validate") == 0
    path = root / "manifest.json"
    manifest = state.obj(path)
    manifest["plan"]["requests"] += 1
    state.atomic(path, manifest)
    with pytest.raises(SystemExit):
        invoke("resume")


def test_explicit_tokenizer_and_matrix_validation(tmp_path):
    plan = Plan.load(CONFIG)
    case = plan.capacity("nano", "sglang")
    kwargs = {
        "python": "python",
        "port": 9000,
        "blocks": case.kv_blocks,
        "log_dir": tmp_path,
        "tokenizer_path": tmp_path,
    }
    args = command(case, **kwargs)
    assert args[args.index("--tokenizer-path") + 1] == str(tmp_path)
    with pytest.raises(ValueError, match="SGLang"):
        command(plan.capacity("nano", "vllm"), **kwargs)
    with pytest.raises(ValueError, match="duplicate"):
        Plan({"a": MODEL}, {"weaveinfer": __version__}, [[128, 32]], [4, 4])


def test_verified_steps_reject_lost_trace(run):
    root, _, invoke = run
    assert invoke("run") == invoke("validate") == 0
    path = next(root.rglob("steps.jsonl"))
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(SystemExit):
        invoke("validate")
    with pytest.raises(SystemExit):
        invoke("report")
    assert not (root / "report/audit.json").exists()


def test_resume_rejects_changed_source(run, monkeypatch):
    root, _, invoke = run
    assert invoke("run", "--limit", "1") == 0
    monkeypatch.setattr(state, "source_digest", lambda _: "changed")
    with pytest.raises(SystemExit):
        invoke("resume")
    assert len(list(root.rglob("complete.json"))) == 1


def test_unsupported_launch_is_retained_and_excluded(tmp_path):
    base = tmp_path / "runs/sglang/olmo/try01"
    (base / "server").mkdir(parents=True)
    (base / "server/server.log").write_text(
        "OlmoHybridForCausalLM has no SGlang implementation and the "
        "Transformers implementation is not compatible with SGLang."
    )
    (base / "error.txt").write_text("startup failed")
    plan = Plan({"olmo": "allenai/Olmo-Hybrid-7B"}, {"sglang": "1.0.1"}, [[128, 32]], [1, 4])
    target = tmp_path / "report"
    assert cli.verify(tmp_path, plan, target) == 0
    assert state.obj(target / "audit.json")["status"] == {"unsupported": 2}
    assert "不支持" in (target / "dashboard.html").read_text()
    with (target / "steps.csv").open() as stream:
        assert not list(csv.DictReader(stream))


def test_nemotron_alignment_uses_selected_root_and_generated_prompts(tmp_path, monkeypatch):
    from weaveinfer.benchmarks import tokenizer
    from weaveinfer.benchmarks.config import NEMOTRON

    class FakeTokenizer(Words):
        all_special_ids = (1,)

        def __call__(self, texts, add_special_tokens=False):
            return {"input_ids": [self.encode(text) for text in texts]}

    base = tmp_path / "weights"
    base.mkdir()
    for file in ("config.json", "tokenizer_config.json", "special_tokens_map.json"):
        state.atomic(base / file, {})
    sequence = {"Sequence": {"id": "A", "type_id": 0}}
    template = {"type": "TemplateProcessing", "single": [{"SpecialToken": {"id": "<s>", "type_id": 0}}, sequence]}
    state.atomic(base / "tokenizer.json", {"post_processor": template})
    monkeypatch.setattr(tokenizer, "make_tokenizer", lambda *args: FakeTokenizer())
    plan = Plan({"n": NEMOTRON}, {"sglang": "1.0.1"}, [[128, 1], [128, 2]], [1], requests=3, warmup=1)
    root = tmp_path / "custom"
    folder = tokenizer.prepare(root, plan, "n", base, FakeTokenizer())
    assert state.obj(folder / "tokenizer.json")["post_processor"]["single"] == [sequence]
    assert state.obj(base / "tokenizer.json")["post_processor"] == template
    checks = state.obj(root / "nano_tokenizer_check.json")["checks"]
    assert [r["prompts"] for r in checks] == [4, 4]
    assert checks[0]["ids_sha256"] != checks[1]["ids_sha256"]


def test_unmarked_summary_never_commits_a_case(run):
    root, ctrl, invoke = run
    assert invoke("run", "--limit", "1") == 0
    marker = next(root.rglob("complete.json"))
    assert (marker.parent / "r1/summary.json").is_file()
    marker.rename(marker.with_suffix(".tmp"))
    assert invoke("validate") == 1
    assert invoke("resume", "--limit", "1") == 0
    assert ctrl["requests"] == 6
    assert len(list(root.rglob("complete.json"))) == 1
    assert len(list(root.rglob("summary.json"))) == 2


def test_report_replaces_stale_step_data_when_no_weaveinfer_case_succeeded(run):
    root, ctrl, invoke = run
    ctrl["startup_failure"] = True
    assert invoke("run") == 1
    steps = root / "report" / "steps.csv"
    steps.parent.mkdir()
    steps.write_text("old,values\n1,2\n")
    assert invoke("report") == 1
    with steps.open() as stream:
        reader = csv.DictReader(stream)
        assert "output_tokens" in reader.fieldnames
        assert not list(reader)
