"""Local fixtures for version matching and warmup-free, pooled measurements."""
import csv
import json
import shutil
from unittest.mock import MagicMock

import pytest

from flexengine.research.analysis.compare_versions import compare, main
from flexengine.research.experiments import compare_versions as experiment

MODEL = "Qwen/Qwen3.5-4B"
IDENTITY = "fixed-transit"


def _write(path, data):
    text = "\n".join(map(json.dumps, data)) if path.suffix == ".jsonl" else json.dumps(data)
    path.write_text(text, encoding="utf8")


def _fixture(root, variant, repeat=1):
    version, policy = variant.split("_", 1)
    folder = root / MODEL.split("/")[-1] / variant / f"r{repeat}"
    engine = folder / "engine-trace"
    engine.mkdir(parents=True)
    config = {
        "model": MODEL, "model_revision": "fixed", "scheduler_policy": policy,
        "dtype": "bfloat16", "attention_backend": "triton", "max_num_seqs": 4,
    }
    command = ["serve", "--model", MODEL, "--policy", policy, "--model-revision", "fixed", "--attention", "triton"]
    api = experiment.VERSIONS[version]
    if version.removesuffix("g") in ("v332", "v34", "v42", "v50"):
        config.update(cuda_graph=version.endswith("g"), hybrid_kernels=True, selective_lm_head=True,
                      cost_microbench=True, batched_decode=True)
    if version.removesuffix("g") in ("v42", "v50"):
        config.update(packed_prefill=True)
    _write(folder / "server.json", {"version": api, "command": command})
    _write(engine / "run_metadata.json", {
        "config": config, "model": MODEL, "model_revision": "fixed", "trace_identity": IDENTITY,
    })
    args = {
        "model": MODEL, "mode": "trace", "trace_identity": IDENTITY, "requests": 3, "warmup_requests": 0,
        "timeout": 20, "seed": 42, "ttft_slo_ms": 100, "itl_slo_ms": 80, "max_output_tokens": 8,
    }
    _write(folder / "client_metadata.json", {"trace_identity": IDENTITY, "args": args, "arrival_window_s": 2})
    ids = [f"{variant}-{repeat}-{i}" for i in range(5)]
    _write(folder / "warmup.json", {"measured_from_step": 4, "server_request_ids": ids[:2]})
    server = [{"request_id": ids[i], "error": None, "finish_reason": "stop", "prompt_tokens": 64 + i,
               "queue_ms": i, "ttft_ms": i + 5, "saved_prefill_tokens": i,
               "output_tokens": (8, 8, 3 + repeat, 2, 1)[i]} for i in (0, 1, 4, 2, 3)]
    _write(engine / "requests.jsonl", server)
    # Two serial warmups, then two bursts. The idle step between bursts must be retained.
    steps = []
    for i, (predicted, actual) in enumerate([(500, 100)] * 4 + [(11, 10), (10, 12), (8, 8)], 1):
        step = {
            "step": i, "running": int(i not in (2, 4, 6, 7)), "waiting": 0, "policy": policy,
            "attention": "triton", "predicted_ms": predicted, "gpu_ms": actual,
        }
        if config.get("hybrid_kernels"):
            step.update(hybrid_kernel_steps=i, cuda_graph_delta={"replays": int(config["cuda_graph"])})
        if version != "v32":
            step["predicted_p50_ms"] = predicted - (2 if i != 7 else 1)
        steps.append(step)
    _write(engine / "steps.jsonl", steps)
    _write(folder / "health.json", {
        "status": "ok", "running": 0, "waiting": 0, "fault": None,
        "requests_total": 5, "requests_completed": 5, "steps": 7,
    })
    items, records = [], []
    for i, intervals in enumerate(([5, 7, 120], [20], [])):
        common = {
            "request_id": f"route-{i}", "seed": i + 42, "slo_class": "short",
            "arrival_offset_ns": i * 500_000_000,
        }
        items.append({**common, "prompt": f"Route {i}", "max_output_tokens": 8})
        records.append({
            **common, "serial": i, "server_request_id": ids[i + 2], "max_tokens_requested": 8,
            "status": 200, "finish_reason": "stop", "completed": True, "timed_out": False, "error": None,
            "planned_t": 500.0 + i * 0.5, "ttft_slo_ms": 100, "itl_slo_ms": 80, "e2e_slo_pass": i == 1,
            "itl_ms": intervals, "sse_text_events": 1 + len(intervals), "sse_max_gap_ms": max(intervals, default=None),
            "e2e_ttft_ms": (19, 59, 119)[i] + repeat,
        })
    _write(root / "workload.json", {"requests": items, "trace_identity": IDENTITY, "arrival_window_s": 2})
    _write(folder / "client_requests.jsonl", records)
    _write(folder / "summary.json", {
        "warmup_requests": 0, "completed_requests": 3, "offered_requests": 3, "failures": 0, "arrival_window_s": 2,
        "drain_seconds": repeat / 2, "wall_seconds": 2 + repeat / 2,
        "arrival_goodput_requests_per_sec": 0.5, "e2e_slo_pass_count": 1,
    })
    return folder


def test_pooled_statistics_exclude_warmups_and_keep_later_idle_steps(tmp_path):
    for variant in ("v32_state_aware", "v33_state_aware", "v33_auto", "v331_auto", "v331_state_aware"):
        for repeat in (1, 2):
            _fixture(tmp_path, variant, repeat)
    main([str(tmp_path)])
    per_run = list(csv.DictReader((tmp_path / "per_run.csv").read_text().splitlines()))
    aggregate = list(csv.DictReader((tmp_path / "aggregate.csv").read_text().splitlines()))
    assert len(per_run) == 10 and len(aggregate) == 5
    assert per_run[0]["steps"] == "3" and per_run[0]["output_tokens"] == "7"
    assert per_run[0]["predicted_p50_mae_ms"] == ""
    for row in aggregate:
        assert row["steps"] == "6" and row["requests"] == "6"
        assert float(row["output_tok_s"]) == round(15 / 5.5, 4)
        assert float(row["wall_goodput_rps"]) == round(2 / 5.5, 4)
        assert float(row["arrival_goodput_rps"]) == 0.5
        assert float(row["e2e_ttft_p50_ms"]) == 60.5
        assert float(row["e2e_ttft_p95_ms"]) == 120.75
        assert float(row["sse_max_gap_p50_ms"]) == 70 and row["sse_max_gap_n"] == "4"
        assert float(row["sse_max_gap_p99_ms"]) == 120
        assert row["ttft_misses"] == row["sse_gap_misses"] == "2"
        assert float(row["queue_mean_ms"]) == 3
        assert float(row["scheduled_to_first_token_mean_ms"]) == 5
        assert row["saved_prefill_tokens"] == "18"
        assert float(row["prediction_mae_ms"]) == 1
        assert float(row["underestimate_pct"]) == pytest.approx(33.3333)
        if row["variant"].startswith("v33"):
            assert float(row["predicted_p50_mae_ms"]) == 2 and row["prediction"] == "P95"


@pytest.mark.parametrize(("path", "keys", "bad"), [
    ("engine-trace/run_metadata.json", ("config", "max_num_seqs"), 99),
    ("engine-trace/run_metadata.json", ("config", "scheduler_policy"), "fcfs"),
    ("client_metadata.json", ("args", "timeout"), 1),
    ("client_metadata.json", ("trace_identity",), "other"),
    ("server.json", ("version",), "3.2.0"),
    ("warmup.json", ("measured_from_step",), 6),
    ("warmup.json", ("server_request_ids", 1), "unknown"),
    ("engine-trace/requests.jsonl", (2, "prompt_tokens"), 44),
    ("engine-trace/steps.jsonl", (5, "predicted_p50_ms"), None),
    ("client_requests.jsonl", (0, "server_request_id"), "unknown"),
    ("client_requests.jsonl", (1, "arrival_offset_ns"), 50),
    ("client_requests.jsonl", (2, "seed"), 500),
    ("client_requests.jsonl", (1, "first_visible_t"), 510),
    ("summary.json", ("e2e_slo_pass_count",), 3),
    ("summary.json", ("wall_seconds",), 1),
    ("health.json", ("running",), 1),
])
def test_reject_incomparable_runs(tmp_path, path, keys, bad):
    _fixture(tmp_path, "v32_decode_first")
    folder = _fixture(tmp_path, "v33_decode_first")
    target = folder / path
    contents = target.read_text()
    data = list(map(json.loads, contents.splitlines())) if path.endswith(".jsonl") else json.loads(contents)
    node = data
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = bad
    _write(target, data)
    with pytest.raises(ValueError, match="v33_decode_first/r1"):
        compare(tmp_path)
    assert not (tmp_path / "aggregate.csv").exists()


def test_mismatched_repetitions_cannot_be_pooled(tmp_path):
    _fixture(tmp_path, "v32_state_aware")
    _fixture(tmp_path, "v33_state_aware", 2)
    with pytest.raises(ValueError, match="unmatched repetitions"):
        compare(tmp_path)


def test_replayed_copy_is_not_an_independent_repeat(tmp_path):
    first = _fixture(tmp_path, "v32_state_aware")
    shutil.copytree(first, first.with_name("r2"))
    with pytest.raises(ValueError, match="reused across runs"):
        compare(tmp_path)


@pytest.fixture
def matrices(tmp_path, monkeypatch):
    source = tmp_path / "baseline"
    other = tmp_path / "baseline33"
    for path in (source, other):
        package = path / "src/flexengine"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
    calls = []

    def replay(root, directory, model, variant, repetition, port, max_num_seqs):
        assert max_num_seqs == 4
        calls.append((directory, variant, repetition))

    monkeypatch.setattr(experiment, "run_one", replay)
    args = ["--baseline", str(source), "--models", MODEL, "--output", str(tmp_path / "report")]
    return args, calls, source, other


def test_three_versions_rotate_in_source_order_and_share_trace(tmp_path, matrices):
    args, calls, source, other = matrices
    trace_path = tmp_path / "report" / "workload.json"
    args = [*args, "--baseline-33", str(other)]
    experiment.main([*args, "--rounds", "1", "--variants", "v32_state_aware", "v33_state_aware", "v33_auto"])
    assert calls == [(source, "v32_state_aware", 1), (other, "v33_state_aware", 1), (other, "v33_auto", 1)]
    old = trace_path.read_bytes()
    assert json.loads(old)["trace_identity"] == "hybrid-scheduler-v33-mixed-24"
    calls.clear()
    experiment.main([*args, "--variants", "v32_state_aware", "v33_auto", "v50_auto"])
    assert trace_path.read_bytes() == old
    order = [(source, "v32_state_aware"), (other, "v33_auto"), (experiment.ROOT, "v50_auto")]
    assert calls == [(path, variant, i + 1) for i in range(3) for path, variant in order[i:] + order[:i]]


def test_current_and_frozen_sources_use_separate_graph_variants(matrices):
    args, calls, source, _ = matrices
    experiment.main(["--baseline-42", str(source), *args[2:], "--rounds", "1"])
    assert calls == [
        (source, "v42_auto", 1), (source, "v42g_auto", 1),
        (experiment.ROOT, "v50_auto", 1), (experiment.ROOT, "v50g_auto", 1),
    ]


def test_missing_current_checkout_is_actionable(matrices, tmp_path, monkeypatch, capsys):
    args, calls, _, _ = matrices
    monkeypatch.setattr(experiment, "ROOT", tmp_path)
    with pytest.raises(SystemExit):
        experiment.main(args)
    assert "current FlexEngine checkout" in capsys.readouterr().err
    assert calls == []


def test_long_replay_has_independent_trace_and_selected_sources(tmp_path, matrices):
    args, calls, source, other = matrices
    args = [*args[2:], "--baseline-331", str(source), "--baseline-33", str(other),
            "--variants", "v33_state_aware", "v331_state_aware",
            "--rounds", "1", "--burst-period-ms", "1500", "--bursts", "8"]
    experiment.main([*args, "--max-output-tokens", "64"])
    trace = json.loads((tmp_path / "report" / "workload.json").read_text())
    assert calls == [(other, "v33_state_aware", 1), (source, "v331_state_aware", 1)]
    assert trace["trace_identity"] != experiment.IDENTITY and trace["arrival_window_s"] == 12
    assert trace["requests"] == experiment.mixed_workload(1500, bursts=8, max_output_tokens=64)
    assert len({r["request_id"] for r in trace["requests"]}) == 48
    assert all(r["max_output_tokens"] == 64 for r in trace["requests"])
    with pytest.raises(SystemExit):
        experiment.main([*args, "--max-output-tokens", "32"])
    assert len(calls) == 2


@pytest.mark.parametrize("extra", [
    ["--max-num-seqs", "0"], ["--max-num-seqs", "-1"],
    ["--bursts", "0"], ["--max-output-tokens", "-1"], ["--max-output-tokens", "513"],
    ["--burst-period-ms", "900"], ["--rounds", "1", "0"], ["--rounds", "1", "1"],
])
def test_invalid_replay_never_launches(matrices, extra):
    args, calls, _, _ = matrices
    with pytest.raises(SystemExit):
        experiment.main(args + extra)
    assert calls == []


def test_patch_requires_exact_api_version(tmp_path):
    folder = _fixture(tmp_path, "v331_auto")
    path = folder / "server.json"
    recorded = json.loads(path.read_text())
    _write(path, {**recorded, "version": "3.3.0"})
    with pytest.raises(ValueError, match="version"):
        compare(tmp_path)


@pytest.mark.parametrize("variant", ["v50_auto", "v50g_auto"])
def test_active_slots_change_only_the_two_server_limits_and_trace_id(tmp_path, monkeypatch, variant):
    from flexengine.serving.cli.server import build_parser

    commands = []
    probe = MagicMock()
    probe.return_value.__enter__.return_value.connect_ex.return_value = 1
    monkeypatch.setattr(experiment.socket, "socket", probe)

    class CapturedCommand(Exception):
        pass

    def capture(command, **kwargs):
        commands.append(command)
        raise CapturedCommand

    monkeypatch.setattr(experiment, "running_server", capture)
    args = [
        "--baseline",
        str(experiment.ROOT),
        "--models",
        MODEL,
        "--variants",
        variant,
        "--rounds",
        "1",
    ]
    traces = []
    for limit in (4, 8):
        output = tmp_path / str(limit)
        with pytest.raises(CapturedCommand):
            experiment.main([*args, "--output", str(output), "--max-num-seqs", str(limit)])
        trace = json.loads((output / "workload.json").read_text())
        traces.append(trace)
        command = commands[-1]
        parsed = build_parser().parse_args(command[3:])
        assert parsed.cuda_graph == variant.startswith("v50g")
        assert parsed.hybrid_kernels and parsed.packed_prefill and parsed.selective_lm_head
        assert parsed.cost_microbench and parsed.batched_decode and parsed.policy == "auto"
        for option in ("--max-num-seqs", "--hybrid-state-slots"):
            index = command.index(option) + 1
            assert command[index] == str(limit)
            command[index] = "limit"
        command[command.index("--trace-dir") + 1] = "trace-dir"
    assert commands[0] == commands[1]
    assert traces[0]["trace_identity"] == experiment.IDENTITY
    assert traces[1] == {**traces[0], "trace_identity": experiment.IDENTITY + "-seqs8"}
    with pytest.raises(SystemExit):
        experiment.main([*args, "--output", str(tmp_path / "4"), "--max-num-seqs", "8"])
    assert len(commands) == 2


@pytest.mark.parametrize(("version", "prefix"), [("3.4.0", "v34"), ("4.0.0", "v40"), ("4.1.0", "v41"), ("4.2.0", "v42")])
def test_hybrid_runs_use_distinct_sources_and_the_same_trace(matrices, monkeypatch, version, prefix):
    monkeypatch.setattr(experiment, "__version__", version)
    args, calls, source, other = matrices
    experiment.main(["--baseline-331", str(source), "--baseline-332", str(other),
                     *args[2:], "--rounds", "1"])
    assert calls == [(source, "v331_auto", 1), (other, "v332_auto", 1),
                     (experiment.ROOT, prefix + "_auto", 1), (experiment.ROOT, prefix + "g_auto", 1)]
    with pytest.raises(SystemExit):
        experiment.main(["--baseline-331", str(source), *args[2:], "--variants", "v332_auto"])


@pytest.mark.parametrize(("baseline", "graph"), [("v34_auto", "v34g_auto"), ("v42_auto", "v50g_auto")])
def test_graph_measurements_must_include_a_replay_after_warmup(tmp_path, baseline, graph):
    _fixture(tmp_path, baseline)
    run = _fixture(tmp_path, graph)
    assert len(compare(tmp_path)[1]) == 2
    trace = run / "engine-trace" / "steps.jsonl"
    steps = list(map(json.loads, trace.read_text().splitlines()))
    for step in steps[4:]:
        step["cuda_graph_delta"]["replays"] = 0
    _write(trace, steps)
    with pytest.raises(ValueError, match="no measured graph replay"):
        compare(tmp_path)


def test_held_out_decode_report_requires_each_bucket_once(tmp_path):
    from flexengine.research.analysis.hybrid_versions import export_decode

    rows = []
    for model in (MODEL, "Qwen/Qwen3.5-9B"):
        for batch in (1, 2, 4, 8, 16):
            row = {"model": model, "batch": batch, "rows": batch * 18, "timed_steps": 15,
                   "native_ms": 3, "slot_ms": 2, "graph_ms": 1}
            for path in ("slot", "graph"):
                for key, value in (("top1", 17), ("js_mean", 0.001), ("js_max", 0.1), ("cos_mean", 0.999)):
                    row[f"{path}_{key}"] = value
            rows.append("..DECODE34 " + json.dumps(row))
    log = tmp_path / "decode.log"
    log.write_text("\n".join(reversed(rows)))
    assert len(export_decode(log, tmp_path)) == 10
    for bad in (rows[:-1], rows + [rows[0]]):
        log.write_text("\n".join(bad))
        with pytest.raises(ValueError, match="decode buckets"):
            export_decode(log, tmp_path)
    log.write_text("\n".join(rows).replace('"graph_ms": 1', '"graph_ms": 0'))
    with pytest.raises(ValueError, match="nonpositive"):
        export_decode(log, tmp_path)
