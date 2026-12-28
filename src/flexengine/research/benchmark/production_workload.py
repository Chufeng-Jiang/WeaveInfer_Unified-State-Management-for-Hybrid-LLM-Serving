"""Deterministic cross-engine production traces and conservative BF16 planning."""
from __future__ import annotations

import json
import math
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from flexengine.inference.models.revisions import MODEL_REVISIONS

# (BF16 text GiB, KV KiB/token, FP32 recurrent + BF16 convolution MiB).
# docs/RTX_5090_MODEL_PLAN_CN.md and docs/FLEXENGINE_3_2_CN.md
LAYOUT = {
    "Qwen/Qwen3-4B": (7.49, 144, 0),
    "Qwen/Qwen3-8B": (15.26, 144, 0),
    "Qwen/Qwen3.5-0.8B": (1.40, 12, 18.84),
    "Qwen/Qwen3.5-4B": (7.83, 32, 49.50),
    "Qwen/Qwen3.5-9B": (16.68, 32, 49.50),
    "allenai/Olmo-Hybrid-7B": (13.84, 120, 52.73),
    "nvidia/NVIDIA-Nemotron-Nano-9B-v2": (16.56, 16, 137.53),
}
PRESSURE = {"low": 1.25, "medium": 0.80, "high": 0.50}
DIMENSIONS = {
    "model": tuple(LAYOUT),
    "engine": ("flex4", "flex32", "vllm", "sglang"),
    "concurrency": (1, 2, 4, 8, 16, 32),
    "input_length": (128, 512, 2048, 4096, 8192),
    "output_length": (32, 128, 256),
    "prefix_share": (0, 25, 50, 75, 90),
    "arrival": ("poisson", "burst", "trace"),
    "pressure": tuple(PRESSURE),
}


@dataclass(frozen=True)
class Case:
    model: str
    engine: str
    concurrency: int
    input_length: int
    output_length: int
    prefix_share: int
    arrival: str
    pressure: str

    def __post_init__(self):
        for key, values in DIMENSIONS.items():
            x = getattr(self, key)
            if key in ("concurrency", "input_length", "output_length"):
                if type(x) is int and x > 0:
                    continue
            elif x in values:
                continue
            raise ValueError(f"invalid {key}: {x}")

    @property
    def id(self):
        return (f"{self.engine}-{self.model.split('/')[-1]}-c{self.concurrency}"
                f"-i{self.input_length}-o{self.output_length}-p{self.prefix_share}-{self.arrival}-{self.pressure}")

    @property
    def prefix_tokens(self):
        return self.input_length * self.prefix_share // 100

    @property
    def kv_blocks(self):
        single = math.ceil((self.input_length + self.output_length) / 16)
        return max(single, math.ceil(single * self.concurrency * PRESSURE[self.pressure]))

    def plan(self, *, gpu_mib=32607, reserve_mib=3072, checkpoint_slots=4):
        if gpu_mib <= 0 or reserve_mib < 0 or checkpoint_slots < 0:
            raise ValueError("invalid VRAM or checkpoint budget")
        weights, kv, state = LAYOUT[self.model]
        state_mib = state * (self.concurrency + checkpoint_slots)
        kv_mib = self.kv_blocks * 16 * kv / 1024
        total = math.ceil(weights * 1024 + kv_mib + state_mib + reserve_mib)
        ok = total <= gpu_mib
        full = math.ceil((self.input_length + self.output_length) / 16) * self.concurrency
        return {
            **asdict(self), "id": self.id, "revision": MODEL_REVISIONS[self.model],
            "kv_blocks": self.kv_blocks, "kv_mib": kv_mib, "state_mib": round(state_mib, 3),
            "kv_capacity_fraction": self.kv_blocks / full, "checkpoint_slots": checkpoint_slots,
            "weights_mib": round(weights * 1024, 2), "reserve_mib": reserve_mib,
            "required_mib": total, "gpu_mib": gpu_mib, "feasible": ok,
            "reason": "fits estimate" if ok else f"estimated total {total} MiB exceeds {gpu_mib} MiB",
        }


def make_tokenizer(model: str, tokenizer_path=None):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if tokenizer_path:
        # Tokenizer-only snapshots may omit the model's config.json.
        path = Path(tokenizer_path)
        file = path / "tokenizer.json" if path.is_dir() else path
        if file.is_file() and (path.is_file() or not (path / "config.json").exists()):
            return PreTrainedTokenizerFast(tokenizer_file=str(file))
    kwargs = {} if tokenizer_path else {"revision": MODEL_REVISIONS[model]}
    return AutoTokenizer.from_pretrained(tokenizer_path or model, trust_remote_code=False, **kwargs)


def _lexical_prompts(case, tokenizer, count, rng, vocabulary, *, contextual):
    """Tokenizers can normalize the first word differently from later words."""
    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    pattern = r"[Ġ▁ ]?([a-zA-Z]{2,14})" if contextual else r"[Ġ▁ ]([a-zA-Z]{2,14})"
    candidates = sorted({m[1] for token in vocabulary if (m := re.fullmatch(pattern, token))})
    rng.shuffle(candidates)
    initial, following = {}, {}
    anchor = None
    for word in candidates:
        first = word if contextual else " " + word
        ids = encode(first)
        if len(ids) == 1:
            initial.setdefault(ids[0], first)
            if anchor is None:
                anchor = first
        if contextual:
            if not anchor:
                continue
            pair = encode(anchor + " " + word)
            if len(pair) == 2 and pair[0] == next(iter(initial)):
                following.setdefault(pair[1], " " + word)
        else:
            following = initial
        if min(len(initial), len(following)) >= max(count, 256):
            break
    # Reserve distinct *token IDs*, not just distinct strings, at the fork.
    branches = following if case.prefix_tokens else initial
    if len(branches) < count or not following or not initial:
        return None
    pool = list(following.values())
    if contextual and case.prefix_tokens:
        prefix = anchor + "".join(rng.choices(pool, k=case.prefix_tokens - 1))
    else:
        prefix = "".join(rng.choices(pool, k=case.prefix_tokens))
    prefix_ids = encode(prefix) if prefix else []
    suffix_length = case.input_length - case.prefix_tokens - 1
    instruction = ". Write an English sentence using these words:" if not contextual else ""
    size = len(encode(instruction)) if instruction else 0
    if size > suffix_length:
        size, instruction = 0, ""
    texts = []
    for first_id, word in list(branches.items())[:count]:
        prompt = prefix + word + "".join(rng.choices(pool, k=suffix_length - size)) + instruction
        ids = encode(prompt)
        if (len(ids) != case.input_length or ids[:case.prefix_tokens] != prefix_ids
                or ids[case.prefix_tokens] != first_id):
            return None
        texts.append(prompt)
    return texts


def prompts(case, tokenizer, count, seed):
    """Build controlled lexical prompts. Every pair diverges at the exact suffix boundary."""
    vocabulary = tokenizer.get_vocab()
    for contextual in (False, True):
        texts = _lexical_prompts(case, tokenizer, count, random.Random(seed), vocabulary, contextual=contextual)
        if texts is not None:
            return texts
    raise ValueError(f"cannot create {count} distinct prompts with the requested token length and prefix boundary")


def arrivals(case, count, rate, seed, trace=None):
    """Offsets in monotonic nanoseconds plus the arrival window in seconds."""
    if not math.isfinite(rate) or rate <= 0 or count < 1:
        raise ValueError("rate and count must be positive")
    if case.arrival == "trace":
        if trace is None:
            raise ValueError("trace replay requires an arrival trace JSON file")
        source = json.loads(Path(trace).read_text(encoding="utf8"))
        offsets = [r["arrival_offset_ns"] for r in source["requests"]]
        window = source["arrival_window_s"]
    elif case.arrival == "burst":
        width = max(2, case.concurrency)
        offsets = [round((i // width) * width * 1e9 / rate) for i in range(count)]
        window = count / rate
    else:
        rng = random.Random(seed)
        offsets = [0]
        for _ in range(count - 1):
            offsets.append(offsets[-1] + round(rng.expovariate(rate) * 1e9))
        window = offsets[-1] / 1e9 + 1 / rate
    if (len(offsets) != count or any(type(t) is not int or t < 0 for t in offsets)
            or offsets != sorted(offsets) or not math.isfinite(window) or window <= offsets[-1] / 1e9):
        raise ValueError("invalid arrival count, offsets or window")
    return offsets, window
