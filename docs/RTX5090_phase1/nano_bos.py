"""Correct SGLang's implicit BOS for Nemotron while preserving text inputs and model weights."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

from phase1 import MODEL_REVISIONS, MODELS, main, matrix
from transformers import AutoTokenizer

from flexengine.research.experiments import managed


def prepare(root):
    model = MODELS["nano"]
    revision = MODEL_REVISIONS[model]
    base = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + model.replace("/", "--")) / "snapshots" / revision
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
    original = AutoTokenizer.from_pretrained(base, local_files_only=True)
    aligned = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    if original.get_vocab() != aligned.get_vocab() or original.all_special_ids != aligned.all_special_ids:
        raise ValueError("Tokenizer vocabulary mismatch")
    checks = []
    for case, _ in matrix("nano", "flex4"):
        src = next((root / "runs/flex4/nano").glob("try*/cases/" + case.id + "/r1/workload.json"))
        trace = json.loads(src.read_text())
        prompts = [i["prompt"] for i in trace["warmup"] + trace["requests"]]
        target = original(prompts, add_special_tokens=False)["input_ids"]
        if len(target) != 66 or any(len(ids) != case.input_length for ids in target):
            raise ValueError("Invalid reference length")
        if (
            aligned(prompts)["input_ids"] != target
            or aligned(prompts, add_special_tokens=False)["input_ids"] != target
        ):
            raise ValueError("Tokenizer output mismatch")
        checks.append(
            {
                "input_length": case.input_length,
                "concurrency": case.concurrency,
                "prompts": len(target),
                "ids_sha256": hashlib.sha256(json.dumps(target).encode()).hexdigest(),
            }
        )
    (root / "nano_tokenizer_check.json").write_text(
        json.dumps(
            {
                "revision": revision,
                "original_sha256": hashlib.sha256(raw).hexdigest(),
                "aligned_sha256": hashlib.sha256(edited.read_bytes()).hexdigest(),
                "original_single": before,
                "aligned_single": template["single"],
                "checks": checks,
            },
            indent=2,
        )
        + "\n"
    )
    print("Verified all", sum(c["prompts"] for c in checks), "Nemotron prompts including warmup", flush=True)
    return folder.resolve()


if __name__ == "__main__":
    path = prepare(Path("results/phase1"))
    default = managed.command

    def command(case, **kwargs):
        if case.engine != "sglang" or case.model != MODELS["nano"]:
            raise ValueError("Only for SGLang + Nemotron")
        return [*default(case, **kwargs), "--tokenizer-path", str(path)]

    with patch.object(managed, "command", command):
        main()
