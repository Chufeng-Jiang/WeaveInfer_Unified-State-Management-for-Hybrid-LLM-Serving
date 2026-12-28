"""Pure decode benchmark validation without GPU or model downloads."""
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest
import torch

from flexengine.execution.state import ExecutionState

script = run_path(str(Path(__file__).resolve().parents[2] / "scripts" / "bench_decode42.py"))


def test_active_rows_and_pooled_latency_denominator():
    samples = [{"graph_ms": i, "gpu_ms": i + 1, "wall_ms": i + 2} for i in (1, 3, 5, 7)]
    result = script["summarize"](14, samples)
    assert result["tokens"] == 56
    assert result["graph_p50_ms"] == 4
    assert result["gpu_mean_ms"] == 5
    assert result["wall_p95_ms"] == pytest.approx(8.7)
    assert result["graph_tok_s"] == 56_000 / 16
    assert result["gpu_tok_s"] == 56_000 / 20
    assert result["wall_tok_s"] == 56_000 / 24
    samples[0]["gpu_ms"] = float("nan")
    with pytest.raises(ValueError, match="timer"):
        script["summarize"](14, samples)


@pytest.mark.parametrize("options", [["--rows", "16", "16"], ["--rows", "17"], ["--steps", "0"],
                                     ["--prefix", "8"], ["--prefix", "2048"]])
def test_reject_ambiguous_benchmarks(tmp_path, options):
    parse = script["parse_args"]
    with pytest.raises(SystemExit):
        parse(["--model", "Qwen/Qwen3.5-4B", "--output", str(tmp_path / "1.json"), *options])


class Event:
    tick = 0

    def __init__(self, *, enable_timing):
        assert enable_timing

    def record(self):
        self.time = Event.tick
        Event.tick += 1

    def synchronize(self):
        pass

    def elapsed_time(self, other):
        return other.time - self.time


@pytest.mark.parametrize("fallback", [False, True])
def test_trial_brackets_real_replays_without_counting_warmup(monkeypatch, fallback):
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    live = {}
    state = SimpleNamespace(try_reserve=lambda key, n: (key, n),
                            commit=lambda lease: live.update([lease]),
                            assert_invariants=lambda: None, release=live.pop)
    replays = []
    graph = SimpleNamespace(replay=lambda: replays.append(dict(live)))
    captured = SimpleNamespace(graph=graph)

    def forward(chunks):
        if fallback:
            return None
        captured.graph.replay()
        return [torch.tensor([0, 1]) for _ in chunks]

    graphs = SimpleNamespace(bucket_for=lambda _: 4, _graphs={4: captured}, forward=forward,
                             stats=dict, stats_delta=lambda _: {"fallbacks": 0, "replays": len(replays)})
    engine = SimpleNamespace(execution=ExecutionState(), graph_manager=graphs, hybrid_state=state, cache=SimpleNamespace(recurrent=live),
                             config=SimpleNamespace(max_num_batched_tokens=32),
                             adapter=SimpleNamespace(forward=lambda chunks, cache, batch: None))
    args = SimpleNamespace(prefix=3, warmup=1, steps=2)
    tokens = [[0, 1, 2, 3, 4]] * 3
    if fallback:
        with pytest.raises(RuntimeError, match="fallback"):
            script["trial"](engine, tokens, args, 1)
    else:
        result = script["trial"](engine, tokens, args, 1)
        assert [r["0"] for r in replays] == [2, 3, 4]
        assert result["graph_mean_ms"] == 1 and result["gpu_mean_ms"] == 3
        assert result["measured_steps"] == 2 and result["tokens"] == 6
        assert result["bucket"] == 4 and result["top1"] == [[1, 1, 1]] * 2
        assert result["input_sha256"] == script["digest"](tokens)
    assert not live and captured.graph is graph
