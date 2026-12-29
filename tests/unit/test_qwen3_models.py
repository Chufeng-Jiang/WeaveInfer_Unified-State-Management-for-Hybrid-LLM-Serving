"""Model identities used for service startup and the Qwen3 experiment matrix."""
from pathlib import Path

import pytest

from weaveinfer.benchmarks.config import Plan
from weaveinfer.core.config import EngineConfig
from weaveinfer.models.revisions import MODEL_REVISIONS

MODELS = {"Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"}


@pytest.mark.parametrize("model", sorted(MODELS | {"Qwen/Qwen3.5-0.8B", "allenai/Olmo-Hybrid-7B",
                                                 "nvidia/NVIDIA-Nemotron-Nano-9B-v2"}))
def test_service_uses_validated_revision_unless_overridden(model, monkeypatch):
    monkeypatch.setenv("WEAVEINFER_MODEL", model)
    monkeypatch.delenv("WEAVEINFER_MODEL_REVISION", raising=False)
    assert EngineConfig.from_env().model_revision == MODEL_REVISIONS[model]
    monkeypatch.setenv("WEAVEINFER_MODEL_REVISION", "other")
    assert EngineConfig.from_env().model_revision == "other"


def test_qwen3_plan_has_distinct_runs():
    plan = Plan.load(Path("benchmarks/configs/phase1.json"))
    cases = [case for tag, model in plan.models.items() if model in MODELS
             for case, _ in plan.matrix(tag, "weaveinfer")]
    assert len({(c.model, c.concurrency, c.input_length, c.output_length) for c in cases}) == len(cases) == 48
    assert {(c.model, c.concurrency) for c in cases} == {
        (model, batch) for model in MODELS for batch in (1, 4, 8, 16)
    }
