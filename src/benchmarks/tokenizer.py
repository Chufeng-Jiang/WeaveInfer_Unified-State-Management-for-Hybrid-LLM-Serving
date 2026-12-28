"""Correct SGLang's implicit BOS for Nemotron while preserving text inputs and model weights."""

import hashlib
import json
import shutil

from flexengine.benchmarks.config import NEMOTRON
from flexengine.benchmarks.state import atomic
from flexengine.research.benchmark.production_workload import make_tokenizer, prompts


def prepare(root, plan, tag, base, original):
    """Verify against the same lexical generator even when FlexEngine is not in this run."""
    revision = plan.revisions[NEMOTRON]
    folder = root / "nano-no-auto-bos"
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer_config.json", "special_tokens_map.json", "config.json"):
        shutil.copyfile(base / name, folder / name)
    raw = (base / "tokenizer.json").read_bytes()
    data = json.loads(raw)
    template = data["post_processor"]
    before = template["single"]
    if template["type"] != "TemplateProcessing" or before != [
        {"SpecialToken": {"id": "<s>", "type_id": 0}},
        {"Sequence": {"id": "A", "type_id": 0}},
    ]:
        raise ValueError("Unexpected template for pinned tokenizer")
    template["single"] = before[1:]
    edited = folder / "tokenizer.json"
    edited.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    aligned = make_tokenizer(NEMOTRON, folder)
    if original.get_vocab() != aligned.get_vocab() or original.all_special_ids != aligned.all_special_ids:
        raise ValueError("Tokenizer vocabulary mismatch")
    checks = []
    for case, seed in plan.matrix(tag, "sglang"):
        warm = prompts(case, original, plan.warmup, seed + plan.requests) if plan.warmup else []
        texts = warm + prompts(case, original, plan.requests, seed)
        target = original(texts, add_special_tokens=False)["input_ids"]
        if len(target) != plan.requests + plan.warmup or any(len(ids) != case.input_length for ids in target):
            raise ValueError("Invalid reference length")
        if (
            aligned(texts)["input_ids"] != target
            or aligned(texts, add_special_tokens=False)["input_ids"] != target
        ):
            raise ValueError("Tokenizer output mismatch")
        checks.append(
            {
                "input_length": case.input_length,
                "output_length": case.output_length,
                "concurrency": case.concurrency,
                "prompts": len(target),
                "ids_sha256": hashlib.sha256(json.dumps(target).encode()).hexdigest(),
            }
        )
    atomic(
        root / "nano_tokenizer_check.json",
        {
            "revision": revision,
            "original_sha256": hashlib.sha256(raw).hexdigest(),
            "aligned_sha256": hashlib.sha256(edited.read_bytes()).hexdigest(),
            "original_single": before,
            "aligned_single": template["single"],
            "checks": checks,
        },
    )
    return folder.resolve()
