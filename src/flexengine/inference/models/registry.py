"""Text-only native adapters. Unknown architectures cannot run arbitrary Hub code."""
from __future__ import annotations

from flexengine.inference.models.nemotron import NemotronAdapter
from flexengine.inference.models.olmo import OlmoAdapter
from flexengine.inference.models.qwen2 import QwenAdapter
from flexengine.inference.models.revisions import MODEL_REVISIONS

ADAPTERS = {
    "qwen2": QwenAdapter, "qwen3": QwenAdapter, "qwen3_5": QwenAdapter,
    "qwen3_5_text": QwenAdapter, "olmo_hybrid": OlmoAdapter, "nemotron_h": NemotronAdapter,
}


def load_adapter(model_id, device="cuda:0", dtype="bfloat16", revision=None,
                 rmsnorm_backend="torch", attention_backend="triton"):
    from transformers import AutoConfig

    revision = revision or MODEL_REVISIONS.get(model_id)
    cfg = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    adapter = ADAPTERS.get(cfg.model_type)
    if adapter is None:
        raise ValueError(f"Unsupported architecture: {cfg.model_type}")
    return adapter.from_pretrained(model_id, device=device, dtype=dtype, revision=revision,
                                   rmsnorm_backend=rmsnorm_backend, attention_backend=attention_backend)
