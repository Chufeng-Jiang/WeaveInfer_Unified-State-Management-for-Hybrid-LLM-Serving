"""Sampling eligibility is decided after reservation, before KV publication."""
from dataclasses import replace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.core.request import Request
from weaveinfer.engine.runtime import Engine
from weaveinfer.execution.executor import sampling_rows
from weaveinfer.execution.state import BatchExecution, ExecutionState
from weaveinfer.models.projection import project_rows
from weaveinfer.scheduler.policies import Chunk
from weaveinfer.serving.cli.server import apply_args, build_parser


def test_projection_selects_only_ready_rows():
    requests = {
        "part": Request("part", [1, 2, 3, 4], 5),
        "last": Request("last", [1, 2, 3, 4], 5, cached_tokens=2),
        "active": Request("active", [1, 2], 5, cached_tokens=2, generated_ids=[3]),
        "replay": Request("replay", [1, 2], 5, generated_ids=[3, 4], replaying=True),
    }
    chunks = [Chunk(name, r.next_inputs(3), r.cached_tokens) for name, r in requests.items()]
    assert sampling_rows(chunks[1:3], requests) is None
    assert sampling_rows([chunks[0], chunks[3]], requests) == ()
    execution = ExecutionState()
    batch = BatchExecution(execution, sampling_rows(chunks, requests))
    assert batch.sampling_rows == (1, 2)
    hidden = torch.arange(18).reshape(9, 2)
    ends = torch.tensor([2, 4, 5, 8])
    shapes = []

    def head(x):
        shapes.append(tuple(x.shape))
        return x * 2

    out = project_rows(hidden, ends, torch.neg, head, batch)
    assert out[0] is out[3] is None
    assert torch.equal(torch.stack(out[1:3]), -2 * hidden[[4, 5]])
    batch = BatchExecution(execution, ())
    assert project_rows(hidden, ends, torch.neg, head, batch) == [None] * 4
    assert shapes == [(2, 2)] and (execution.projected_rows, execution.skipped_rows) == (2, 6)
    for invalid in ((0, 0), (3, 2), (-1,), (4,)):
        batch = BatchExecution(execution, invalid)
        with pytest.raises(ValueError, match="sampling row"):
            project_rows(hidden, ends, torch.neg, head, batch)


@pytest.mark.parametrize("enabled", [False, True])
def test_projection_rows_follow_live_chunks_and_are_reset(conf, enabled):
    from conftest import TinyAdapter

    class Recording(TinyAdapter):
        def __init__(self):
            super().__init__()
            self.rows = []

        def forward(self, chunks, cache, batch):
            self.rows.append(batch.sampling_rows)
            logits = super().forward(chunks, cache, batch)
            return [x if batch.sampling_rows is None or i in batch.sampling_rows else None
                    for i, x in enumerate(logits)]

    adapter = Recording()
    engine = Engine(replace(conf, selective_lm_head=enabled, prefill_chunk_size=2), adapter)
    req = engine.submit("ABCDE", max_tokens=2)
    while not req.generated_ids:
        assert engine.step() and not engine.fault
        assert not hasattr(engine.cache, "sampling_rows") and not hasattr(engine.execution, "sampling_rows")
    assert engine.step()
    assert adapter.rows == ([(), (), None, None] if enabled else [None] * 4)
    assert len(req.generated_ids) == 2
    engine.stop()


def test_hybrid_execution_options(monkeypatch):
    for key in ("HYBRID_KERNELS", "SELECTIVE_LM_HEAD", "COST_MICROBENCH"):
        monkeypatch.setenv("WEAVEINFER_" + key, "false")
    args = build_parser().parse_args(["--hybrid-kernels", "--cost-microbench", "--no-selective-lm-head"])
    apply_args(args)
    cfg = EngineConfig.from_env()
    assert cfg.hybrid_kernels and cfg.cost_microbench and not cfg.selective_lm_head
