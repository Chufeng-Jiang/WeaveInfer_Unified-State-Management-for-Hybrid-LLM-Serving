"""No checkpoints, network or CUDA required for the 4.0 client tests."""
import csv
import hashlib
import json
import string
from contextlib import contextmanager
from dataclasses import replace
from itertools import combinations, product

import httpx
import pytest

from flexengine.research.benchmark.production import Case, analyze, plan, run_case
from flexengine.research.benchmark.production_http import join_tokens
from flexengine.research.benchmark.production_workload import DIMENSIONS, arrivals, prompts

CASE = Case("Qwen/Qwen3.5-4B", "flexengine", 4, 128, 32, 50, "burst", "low")


class Words:
    """One ID per whitespace-delimited word."""

    def get_vocab(self):
        return {"Ġ" + a + b: i for i, (a, b) in enumerate(product(string.ascii_lowercase, repeat=2))}

    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        # Punctuation is its own token.
        return text.replace(".", " .").split()


@pytest.mark.parametrize("percentage", [0, 25, 50, 75, 90])
def test_exact_pairwise_prefix(percentage):
    tok = Words()
    case = replace(CASE, prefix_share=percentage)
    inputs = list(prompts(case, tok, 10, 17))
    assert inputs == list(prompts(replace(case, engine="sglang"), tok, 10, 17))
    ids = [tok.encode(s, add_special_tokens=False) for s in inputs]
    assert all(len(seq) == 128 for seq in ids)
    for a, b in combinations(ids, 2):
        assert next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y) == 128 * percentage // 100


def test_exact_prefix_refuses_insufficient_vocabulary():
    with pytest.raises(ValueError, match="distinct"):
        list(prompts(CASE, Words(), 677, 0))


def test_all_dimensions_and_pressure_filter(tmp_path):
    assert len(DIMENSIONS["model"]) == 7
    assert set(DIMENSIONS["engine"]) == {"flexengine", "vllm", "sglang"}
    assert CASE.id == "flexengine-Qwen3.5-4B-c4-i128-o32-p50-burst-low"
    assert [replace(CASE, pressure=p).kv_blocks for p in ("low", "medium", "high")] == [50, 32, 20]
    path = tmp_path / "matrix.jsonl"
    args = {"model": ["Qwen/Qwen3-8B"], "engine": ["flexengine", "sglang"], "concurrency": [1, 32],
            "input_length": [8192], "output_length": [128], "prefix_share": [0], "arrival": ["poisson"],
            "pressure": ["low"]}
    assert plan(path, **args) == {"total": 4, "feasible": 2, "written": 4}
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert all(r["requests"] == 1000 and r["repeats"] == 3 and r["reason"] for r in rows)
    assert plan(tmp_path / "pruned.jsonl", only_feasible=True, **args)["written"] == 2
    with pytest.raises(FileExistsError):
        plan(path, **args)
    with pytest.raises(ValueError, match="smoke"):
        plan(tmp_path / "formal", requests=999, **args)


def test_trace_and_offered_arrivals(tmp_path):
    poisson = replace(CASE, arrival="poisson")
    assert arrivals(poisson, 8, 3, 11) == arrivals(poisson, 8, 3, 11)
    assert arrivals(CASE, 8, 4, 0) == ([0] * 4 + [10**9] * 4, 2)
    trace = replace(CASE, arrival="trace")
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"requests": [{"arrival_offset_ns": t} for t in (0, 4)], "arrival_window_s": 1}))
    assert arrivals(trace, 2, 1, 5, path) == ([0, 4], 1)
    with pytest.raises(ValueError, match="invalid arrival"):
        arrivals(trace, 4, 1, 5, path)
    with pytest.raises(ValueError, match="requires"):
        arrivals(trace, 2, 1, 5)


def _serve(monkeypatch, engine_trace=None, failures=False, usage=True):
    sent = []
    client = httpx.AsyncClient

    def respond(request):
        req = json.loads(request.content)
        sent.append(req)
        n = len(sent)
        if failures and n == 1:
            return httpx.Response(429, text="busy")
        if failures and n == 2:
            return httpx.Response(200, text="data: [DONE]\n\n")
        frames = [
            {"id": str(n), "choices": [{"text": text, "finish_reason": finish}]}
            for text, finish in (("my test", None), (" output", None), ("", "stop"))
        ]
        if engine_trace is not None:
            assert "stream_options" not in req
            with engine_trace.open("a") as out:
                out.write(json.dumps({"request_id": str(n), "finish_reason": "stop", "prompt_tokens": 128,
                                      "output_tokens": 4, "itl_ms": [1, 2, 3]}) + "\n")
        elif usage:
            assert req["stream_options"] == {"include_usage": True} and not req["add_special_tokens"]
            frames.append({"choices": [], "usage": {"prompt_tokens": 128, "completion_tokens": 4}})
        body = "".join(f"data: {json.dumps(f)}\n\n" for f in frames)
        if not failures or n != 3:
            body += "data: [DONE]\n\n"
        return httpx.Response(200, text=body)

    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    return sent


def _run(case, output, **kwargs):
    return run_case(case, output=output, url="http://localhost/v1/completions", tokenizer=Words(),
                    requests=4, repeats=1, warmup=0, smoke=True, **kwargs)


def test_matched_usage_and_trace_are_not_sse_counts(tmp_path, monkeypatch):
    trace = tmp_path / "requests.jsonl"
    with monkeypatch.context() as m:
        a = _serve(m, trace)
        one = _run(CASE, tmp_path / "first", engine_trace=tmp_path)
        assert one["token_itl_p50_ms"] == 2 and one["sse_gap_n"] == 4
        assert one["output_tokens"] == 16 and one["slo_pass"] == 4
        assert one["visible_tok_s"] == 12 and one["output_tok_s"] == 16
        with pytest.raises(FileExistsError):
            _run(CASE, tmp_path / "first")
    with monkeypatch.context() as m:
        b = _serve(m)
        two = _run(replace(CASE, engine="vllm"), tmp_path / "second")
        assert two["sse_gap_n"] == 4 and two["token_itl_p50_ms"] is None
        assert two["output_tokens"] == 16 and two["goodput_rps"] == 4
        assert [r["prompt"] for r in a] == [r["prompt"] for r in b]
        assert one["workload_sha256"] == two["workload_sha256"]
    assert analyze(tmp_path, tmp_path / "report") == {"runs": 2, "matched_pairs": 1, "requests": 8}
    with (tmp_path / "report/comparisons.csv").open() as f:
        pair, = csv.DictReader(f)
        assert pair["baseline"] == "vllm" and float(pair["output_tok_s_change_pct"]) == 0
        assert pair["token_itl_p95_ms_change_pct"] == ""
    path = tmp_path / "first/r1/workload.json"
    data = json.loads(path.read_text())
    data["requests"][0]["prompt"] = "substitution"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="inconsistent workload"):
        analyze(tmp_path, tmp_path / "report2")


def test_rejections_and_bad_sse_are_offered_load(tmp_path, monkeypatch):
    _serve(monkeypatch, failures=True)
    stats = _run(replace(CASE, engine="sglang"), tmp_path)
    assert stats["requests"] == 4 and stats["rejected"] == 1
    assert stats["completed"] == stats["slo_pass"] == 1 and stats["failures"] == 3
    assert stats["slo_pct"] == 25
    rows = [json.loads(line) for line in (tmp_path / "r1/requests.jsonl").read_text().splitlines()]
    assert "EOF" in rows[2]["error"] and rows[3]["server_request_id"] == "4"


def test_no_usage_does_not_estimate_actual_throughput(tmp_path, monkeypatch):
    _serve(monkeypatch, usage=False)
    stats = _run(replace(CASE, engine="vllm"), tmp_path)
    assert stats["output_tok_s"] is None and stats["visible_tok_s"] == 12


def test_mismatched_prompt_length_rejected():
    row = {"completed": True, "server_request_id": "one", "input_tokens": 129,
           "token_source": "usage", "output_tokens": 4, "text": "ok"}
    with pytest.raises(ValueError, match="prompt tokens"):
        join_tokens([row], Words(), CASE, None)


def test_repeated_runs_require_matching_slo_and_arrivals(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        _serve(m, tmp_path / "trace.jsonl")
        stats = run_case(CASE, output=tmp_path / "a", url="http://localhost/v1/completions",
                         tokenizer=Words(), requests=2, repeats=3, warmup=1, smoke=True,
                         engine_trace=tmp_path / "trace.jsonl")
        assert stats["requests"] == 6
        assert len({json.loads(p.read_text())["workload_sha256"] for p in tmp_path.glob("a/r*/summary.json")}) == 3
        assert len((tmp_path / "trace.jsonl").read_text().splitlines()) == 9
    with monkeypatch.context() as m:
        _serve(m)
        run_case(replace(CASE, engine="vllm"), output=tmp_path / "b", url="http://localhost/v1/completions",
                 tokenizer=Words(), requests=2, repeats=3, warmup=1, smoke=True, itl_slo_ms=150)
    report = tmp_path / "report"
    assert analyze(tmp_path, report)["matched_pairs"] == 0
    assert all(r["audited"] and r["output_tok_s_cv_pct"] == 0 for r in json.loads((report / "runs.json").read_text()))
    with (report / "rounds.csv").open() as f:
        trials = list(csv.DictReader(f))
    assert [int(r["round_seed"]) for r in trials] == [42, 46, 50] * 2
    for trial in trials:
        assert trial["independent_servers"] == trial["formal"] == "False"
        assert 0 <= float(trial["dispatch_ttft_p95_ms"]) <= float(trial["ttft_p95_ms"])


def test_analysis_retains_missing_observations_and_excludes_failed_runs(tmp_path, monkeypatch):
    with monkeypatch.context() as m:
        _serve(m, tmp_path / "trace.jsonl")
        _run(CASE, tmp_path / "a", engine_trace=tmp_path / "trace.jsonl")
    with monkeypatch.context() as m:
        _serve(m, failures=True)
        _run(replace(CASE, engine="sglang"), tmp_path / "b")
    assert analyze(tmp_path, tmp_path / "report")["matched_pairs"] == 0
    assert not (tmp_path / "report/comparisons.csv").exists()


def test_restarts_wrap_only_replay_and_trace_join(tmp_path, monkeypatch):
    sequence = []

    @contextmanager
    def start(number, folder):
        assert folder == tmp_path / f"r{number}" and (folder / "workload.json").is_file()
        sequence.append(("startup", number))
        trace = folder / "trace.jsonl"
        with monkeypatch.context() as m:
            _serve(m, trace)
            yield "http://localhost/v1/completions", trace
        assert (folder / "requests.jsonl").is_file()
        assert not (folder / "summary.json").exists()
        sequence.append(("exit", number))

    stats = run_case(CASE, output=tmp_path, round_context=start, tokenizer=Words(), requests=4,
                     repeats=2, warmup=1, smoke=True)
    assert sequence == [("startup", 1), ("exit", 1), ("startup", 2), ("exit", 2)]
    assert stats["independent_servers"] and not stats["formal"]
    assert stats["completed"] == 8 and stats["output_tokens"] == 32


def test_legacy_smoke_without_restart_metadata(tmp_path, monkeypatch):
    _serve(monkeypatch)
    stats = _run(replace(CASE, engine="vllm"), tmp_path)
    stats.pop("independent_servers")
    stats.pop("formal")
    (tmp_path / "aggregate.json").write_text(json.dumps(stats))
    assert analyze(tmp_path, tmp_path / "report")["requests"] == 4


@pytest.mark.parametrize("ratio", [0, 50, 90])
def test_tokenizer_with_distinct_initial_and_continuation_ids(ratio):
    class Contextual(Words):
        def get_vocab(self):
            return {k[1:]: v for k, v in super().get_vocab().items()}

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            pieces = text.split()
            return ["start:" + pieces[0], *pieces[1:]] if pieces else []

    case = replace(CASE, prefix_share=ratio)
    tok = Contextual()
    texts = prompts(case, tok, 7, 11)
    ids = [tok.encode(text, add_special_tokens=False) for text in texts]
    assert {len(tokens) for tokens in ids} == {case.input_length}
    assert len({tuple(tokens[:case.prefix_tokens]) for tokens in ids}) == 1
    assert len({tokens[case.prefix_tokens] for tokens in ids}) == 7


def test_managed_retries_do_not_double_count(tmp_path, monkeypatch):
    _serve(monkeypatch)
    for i in range(1, 4):
        folder = tmp_path / f"attempt-{i:03}"
        folder.mkdir()
        (folder / "plan.json").write_text("{}")
        _run(replace(CASE, engine="vllm"), folder / "client")
    (tmp_path / "attempt-001/error.json").write_text("{}")
    result = tmp_path / "attempt-003/client/aggregate.json"
    (tmp_path / "complete.json").write_text(json.dumps(
        {"attempt": "attempt-003", "sha256": hashlib.sha256(result.read_bytes()).hexdigest()}))
    assert analyze(tmp_path, tmp_path / "report")["requests"] == 4
    result.write_text(result.read_text() + "\n")
    with pytest.raises(ValueError, match="modified managed"):
        analyze(tmp_path, tmp_path / "report2")


def test_restarted_run_checks_each_server_and_excludes_profiled_pairs(tmp_path, monkeypatch):
    @contextmanager
    def lifetime(i, client):
        server = client.parent.parent / f"server-{i}"
        folder = server / "trace"
        folder.mkdir(parents=True)
        args = ["--profile-kernels"] if i == 2 else []
        (server / "server.json").write_text(json.dumps({"command": args}))
        with monkeypatch.context() as m:
            trace = folder / "requests.jsonl"
            _serve(m, trace)
            yield "http://localhost/v1/completions", trace

    root = tmp_path / "managed"
    run_case(CASE, output=root / "client", round_context=lifetime, tokenizer=Words(), requests=4,
             repeats=2, warmup=1, smoke=True)
    report = tmp_path / "report"
    analyze(root, report)
    assert json.loads((report / "runs.json").read_text())[0]["profiling"] is True
    with (report / "engine.csv").open() as stream:
        assert [r["matched_requests"] for r in csv.DictReader(stream)] == ["4", "4"]
    trace = root / "server-2/trace/requests.jsonl"
    trace.rename(trace.with_suffix(".incomplete"))
    with pytest.raises(ValueError, match="missing independent request trace"):
        analyze(root, tmp_path / "report2")
