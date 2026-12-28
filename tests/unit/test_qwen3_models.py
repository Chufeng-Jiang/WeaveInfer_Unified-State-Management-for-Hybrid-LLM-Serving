"""Model identities used for service startup and the Qwen3 experiment matrix."""
from pathlib import Path

import pytest

from weaveinfer.core.config import EngineConfig
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.experiments.matrix import load_matrix

MODELS = {"Qwen/Qwen3-4B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3-8B", "Qwen/Qwen3.5-9B"}


@pytest.mark.parametrize("model", sorted(MODELS | {"Qwen/Qwen3.5-0.8B", "allenai/Olmo-Hybrid-7B",
                                                 "nvidia/NVIDIA-Nemotron-Nano-9B-v2"}))
def test_service_uses_validated_revision_unless_overridden(model, monkeypatch):
    monkeypatch.setenv("WEAVEINFER_MODEL", model)
    monkeypatch.delenv("WEAVEINFER_MODEL_REVISION", raising=False)
    assert EngineConfig.from_env().model_revision == MODEL_REVISIONS[model]
    monkeypatch.setenv("WEAVEINFER_MODEL_REVISION", "other")
    assert EngineConfig.from_env().model_revision == "other"


def test_qwen3_e1_has_distinct_runs():
    specs = load_matrix(Path("data/config/qwen3_matrix.json"))
    e1 = [s for s in specs if s.experiment == "E1"]
    assert len(e1) == len({s.name for s in e1}) == 16
    assert {(s.model, s.concurrency) for s in e1} == {
        (model, batch) for model in MODELS for batch in (1, 2, 4, 8)
    }
