"""Ablate the sources of Qwen3.5 mixed-batch drift on a frozen FlexEngine build.

Run in a clean process with --model Qwen/Qwen3.5-4B. The probes use the
same teacher-forced workload as test_packed41. Times measured under hooks
and substitutions are not intended for benchmarking.
"""
from __future__ import annotations

import argparse
import json
import runpy
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from flexengine import __version__
from flexengine.core.config import EngineConfig
from flexengine.engine.runtime import Engine
from flexengine.kernels.attention.paged import attention_for_request
from flexengine.models.linear_state import run_delta
from flexengine.models.qwen.adapter import QwenAdapter
from flexengine.models.revisions import MODEL_REVISIONS


def emit(kind, **values):
    print("PRECISION42", json.dumps(dict(kind=kind, **values), allow_nan=False), flush=True)


class ProbeAdapter(QwenAdapter):
    """Swap one operator family at a time inside a packed forward."""

    mode = "packed"

    def _packed_forward(self, chunks, cache, states, x, positions, execution):
        from flexengine.kernels.attention import paged_attention
        from flexengine.kernels.deltanet import packed_qwen
        from flexengine.kernels.deltanet.hybrid_qwen import delta_decode

        lengths = [len(c.input_ids) for c in chunks]
        n = next(i for i, size in enumerate(lengths) if size > 1)
        if any(size == 1 for size in lengths[n:]) or any(c.start == 0 for c in chunks[:n]):
            raise ValueError("probe expects cached decode rows then multi-token prefill rows")
        original_attention = paged_attention.triton_paged_decode_batch

        def native_mixer(mixer, h, pool, layer, rows, token_meta):
            pieces = []
            if n:
                active = torch.ones(n, device=h.device, dtype=torch.bool)
                pieces.append(delta_decode(mixer, h[:n], pool.conv, pool.recurrent, rows[:n, 2], layer, active))
            pieces.append(run_delta(SimpleNamespace(linear_attn=mixer), h[n:], lengths[n:], states[n:]))
            return torch.cat(pieces)

        def native_attention(q, cache, layer, tables, positions, active, gate):
            # The packed path has already scattered private KV rows.
            pieces = []
            if n:
                pieces.append(original_attention(q[:n], cache, layer, tables[:n], positions[:n],
                                                 active[:n], gate=gate[:n]))
            start = n
            for c, size in zip(chunks[n:], lengths[n:], strict=True):
                span = slice(start, start + size)
                value = attention_for_request(q[span], cache, layer, c.request_id, c.start + size,
                                              positions[span], backend="materialized")
                pieces.append(value * gate[span].sigmoid())
                start += size
            return torch.cat(pieces)

        with ExitStack() as stack:
            if self.mode in ("native-mixer", "both"):
                stack.enter_context(patch.object(packed_qwen, "delta_chunks", native_mixer))
            if self.mode in ("native-attention", "both"):
                stack.enter_context(patch.object(paged_attention, "triton_paged_decode_batch", native_attention))
            return super()._packed_forward(chunks, cache, states, x, positions, execution)


def capture_seed(engine, prefix, suffixes, probe):
    trace = {}

    def capture(name, module, output=False):
        def record(module, inputs, result):
            if name not in trace:
                tensor = result if output else inputs[0]
                trace[name] = tensor.reshape(-1).clone()
        hooks.callback(module.register_forward_hook(record).remove)

    with ExitStack() as hooks:
        for i, layer in enumerate(engine.adapter.model.model.layers):
            if layer.block_type == "linear_attention":
                mixer = layer.linear_attn
                for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                    capture(f"{i}.{name}", getattr(mixer, name), True)
                capture(f"{i}.gated_delta", mixer.out_proj)
            else:
                capture(f"{i}.gated_attention", layer.self_attn.o_proj)
            capture(f"{i}.post_mixer", layer.post_attention_layernorm)
            capture(f"{i}.mlp", layer.mlp, True)
        capture("logits", engine.adapter.model.lm_head, True)
        snapshot = probe._seed(engine, prefix, suffixes)
    return trace, snapshot


def residuals(reference, candidate):
    names = list(reference)
    values = []
    for name in names:
        x, y = reference[name], candidate[name]
        diff = (x.float() - y.float()).abs()
        values.append(torch.stack(((x != y).float().mean(), diff.mean(), diff.amax())))
    results = torch.stack(values).tolist()
    return [{"site": name, "mismatch_fraction": fraction, "mean_abs": mean, "max_abs": peak}
            for name, (fraction, mean, peak) in zip(names, results, strict=True) if fraction]


def compare(engines, snapshots, suffixes, probe):
    # Keep the slot rotation, private history lengths and graph padding of the published 4.1 study.
    for prefill in (1, 2):
        for trial in range(probe.WARMUP + probe.TRIALS):
            order = [str((7 * i + trial * 3) % probe.N) for i in range(probe.N)]
            decode, fresh = order[:-prefill], order[-prefill:]
            for engine, snapshot in zip(engines, snapshots, strict=True):
                manager = engine.hybrid_state
                for key in fresh:
                    manager.release(key)
                torch.cuda.synchronize()
                for key in reversed(fresh):
                    manager.restore(key, snapshot)
            pos = engines[0].hybrid_state.positions
            assert pos == engines[1].hybrid_state.positions

            def one(key, pos=pos):
                return probe.Chunk(key, [suffixes[key][pos[key] - probe.PREFIX]], pos[key])

            mixed = [one(key) for key in decode]
            mixed += [probe.Chunk(key, suffixes[key][:64], probe.PREFIX) for key in fresh]
            out = [probe._step(engine, mixed)[0] for engine in engines]
            yield "mixed", prefill, trial, mixed, out
            replay = [one(key) for key in reversed(order[1:])]
            graph = [probe._step(engine, replay, graph=True)[0] for engine in engines]
            yield "graph", prefill, trial, replay, graph


def measure(engines, snapshots, suffixes, probe, mode):
    scores, mismatches = [], []
    for stage, prefill, trial, chunks, (left, right) in compare(engines, snapshots, suffixes, probe):
        metrics = probe._metrics(left, right)
        scores.append(metrics)
        for row in torch.nonzero(metrics[:, 0] == 0).flatten().tolist():
            key = chunks[row]
            ranks = left[row].float().topk(2).values
            mismatches.append({
                "stage": stage, "prefill": prefill, "trial": trial, "request": key.request_id, "start": key.start,
                "original": left[row].argmax().item(), "packed": right[row].argmax().item(),
                "reference_margin": (ranks[0] - ranks[1]).item(),
                "cosine": metrics[row, 1].item(), "js": metrics[row, 2].item(),
            })
    agree, cosine, js = torch.cat(scores).unbind(1)
    emit("rows", mode=mode, positions=len(agree), top1_equal=int(agree.sum().item()),
         cosine_min=cosine.amin().item(), js_max=js.amax().item(), mismatches=mismatches)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B", choices=("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"))
    modes = ("packed", "native-mixer", "native-attention", "native-seed", "both")
    parser.add_argument("--variants", nargs="+", choices=modes, default=modes)
    args = parser.parse_args()
    probe = SimpleNamespace(**runpy.run_path(str(Path(__file__).resolve().parents[1] / "tests/gpu/test_packed41.py")))
    revision = MODEL_REVISIONS[args.model]
    emit("environment", model=args.model, version=__version__, revision=revision, torch=torch.__version__)
    adapter = ProbeAdapter.from_pretrained(args.model, revision=revision, attention_backend="triton")
    prefix, suffixes = probe._inputs(adapter.tokenizer)
    config = EngineConfig(model=args.model, model_revision=revision, attention_backend="triton",
                          hybrid_kernels=True, cuda_graph=True, max_num_seqs=probe.N, max_model_len=256,
                          kv_num_blocks=256, max_num_batched_tokens=512, prefix_cache=True,
                          checkpoint_slots=1, checkpoint_policy="fixed", checkpoint_interval=probe.PREFIX,
                          # Operator substitutions target the token-packed path, not grouped kernels.
                          packed_prefill=False, packed_numerics="fast", trace_steps=False)
    for mode in args.variants:
        engines = [Engine(config, adapter), Engine(replace(config, packed_prefill=True), adapter)]
        try:
            adapter.mode = mode
            execution = engines[1].execution
            features = execution.capabilities
            execution.capabilities = replace(features, packed_prefill=mode != "native-seed")
            ref, ref_snapshot = capture_seed(engines[0], prefix, suffixes, probe)
            got, snapshot = capture_seed(engines[1], prefix, suffixes, probe)
            execution.capabilities = features
            changes = residuals(ref, got)
            emit("prefix", mode=mode, first=changes[:4], different_sites=len(changes), observed_sites=len(ref))
            del ref, got
            measure(engines, [ref_snapshot, snapshot], suffixes, probe, mode)
        finally:
            for engine in engines:
                for key in list(engine.cache.recurrent):
                    engine.hybrid_state.release(key)
                engine.stop()
            torch.cuda.synchronize()


if __name__ == "__main__":
    main()
