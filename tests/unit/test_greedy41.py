"""Greedy publication must preserve scalar semantics for mixed executor rows."""
from types import SimpleNamespace

import pytest
import torch

from flexengine.core.request import Request
from flexengine.engine.runtime import Engine
from flexengine.execution.executor import sampling_rows
from flexengine.execution.sampling.sampler import batched_greedy, sample
from flexengine.scheduler.policies import Chunk


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("graph", [True, False])
@torch.inference_mode()
def test_greedy_reads_adjacent_views_once_without_repacking(monkeypatch, dtype, graph):
    # Non-zero offset, extra graph padding, tied maxima and multiple NaNs.
    matrix = torch.tensor([[8., 2., 3.], [4., 4., 2.], [1., float("nan"), float("nan")],
                           [2., 5., 9.], [0., 8., 3.]], dtype=dtype)[1:4]
    rows = list(matrix.unbind()) if graph else [matrix[i] for i in range(len(matrix))]
    outputs = rows if graph else [None, rows[0], rows[1], None, rows[2]]
    expected = {i: sample(row, 0., 0) for i, row in enumerate(outputs) if row is not None}
    reads = []
    tolist = torch.Tensor.tolist

    def record(self):
        reads.append(self.shape)
        return tolist(self)

    def forbidden(*args, **kwargs):
        pytest.fail("stacked contiguous logits or synchronized a scalar")

    monkeypatch.setattr(torch, "stack", forbidden)
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "tolist", record)
    assert batched_greedy(outputs, range(len(outputs))) == expected
    assert reads == [(3,)]


def test_nonadjacent_greedy_reads_only_token_ids(monkeypatch):
    storage = torch.tensor([[0., 2., 1.], [5., 1., 1.], [3., 3., 4.]])
    rows = [storage[2], storage[0], storage[1].clone(), storage[:, 2]]
    stack = torch.stack
    shapes = []

    def record(tensors):
        shapes.extend(x.shape for x in tensors)
        return stack(tensors)

    monkeypatch.setattr(torch, "stack", record)
    assert batched_greedy(rows, [0, 1, 2, 3]) == {0: 2, 1: 1, 2: 0, 3: 2}
    assert shapes == [()] * 4


@pytest.mark.parametrize("selective", [True, False])
def test_mixed_sampling_ignores_replay_partial_and_stochastic_rows(selective):
    reqs = [
        Request("partial", [1, 2, 3], 3),
        Request("last", [2], 3),
        Request("rng", [1, 2], 3, temperature=0.7),
        Request("replay", [1], 3, generated_ids=[3], replaying=True),
        Request("decode", [1], 3, generated_ids=[3], cached_tokens=1),
    ]
    chunks = [Chunk(r.request_id, r.next_inputs(2), r.cached_tokens) for r in reqs]
    ready = sampling_rows(chunks, {r.request_id: r for r in reqs})
    assert ready == (1, 2, 4)
    matrix = torch.tensor([[0., 0., 1.], [4., 3., 2.], [3., 4., 5.], [2., 0., 0.], [1., 2., 0.]])
    outputs = [v if not selective or i in ready else None for i, v in enumerate(matrix)]
    greedy = batched_greedy(outputs, (i for i in ready if not reqs[i].temperature))
    assert greedy == {1: 0, 4: 1}
    assert batched_greedy(outputs, []) == {}
    assert batched_greedy(outputs, [1]) == {}


def test_checkpoint_deadline_scan_only_at_prompt_boundaries():
    captures = []
    manager = SimpleNamespace(evictions=0, capture=lambda req, slack: captures.append(req.cached_tokens))
    owner = SimpleNamespace(checkpoints=manager, metrics=SimpleNamespace(registry=None))
    req = Request("d", [1, 2], 3, cached_tokens=3, generated_ids=[1, 2])
    # No running collection is available on the decode fast path.
    Engine._maybe_insert_prefix(owner, req)
    assert not captures
    req.cached_tokens = len(req.prompt_ids)
    owner.running = {}
    Engine._maybe_insert_prefix(owner, req)
    assert captures == [2]
