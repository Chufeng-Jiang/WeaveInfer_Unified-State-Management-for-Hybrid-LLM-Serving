"""WEAVEINFER_RUN_SCHEDULER_TESTS=1 python -m pytest -q -s tests/gpu/test_cost332_gpu.py"""

import os
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.scheduler.cost_model.model import ArchitectureCost

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_SCHEDULER_TESTS") != "1", reason="GPU calibration test disabled"),
]


def test_cuda_d2d_gemm_calibration():
    config = replace(EngineConfig(), device="cuda:0", dtype="bfloat16", cost_microbench=True)
    # No network or weights required. Use the same path as a serving engine.
    adapter = SimpleNamespace(
        config=SimpleNamespace(), model=torch.nn.Linear(8, 8, device="meta"), device="cuda:0"
    )
    cost = ArchitectureCost(adapter, 32768, 48 * 2**20)
    rng = torch.cuda.get_rng_state(adapter.device)
    cost.configure(config)
    assert torch.equal(rng, torch.cuda.get_rng_state(adapter.device))
    result = cost.stats()["microbench"]
    print("cost_microbench", result, flush=True)
    assert result["copy_ms"] > 0 and result["gemm_ms"] > 0
    assert cost.bandwidth == pytest.approx(2 * result["copy_bytes"] / result["copy_ms"])
    assert cost.compute == pytest.approx(2 * result["gemm_dim"] ** 3 / result["gemm_ms"])
    assert cost.predict(32, 3, 512, 4) > 0
    assert cost.save_ms == pytest.approx(0.01 + cost.state_bytes / cost.bandwidth)
    assert cost.observations == 0
