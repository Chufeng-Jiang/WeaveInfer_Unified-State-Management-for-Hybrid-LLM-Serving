"""Direct-slot and CUDA Graph checks for hybrid generation."""
import gc
import os
from dataclasses import replace
from statistics import median

import pytest
import torch

from weaveinfer.core.config import EngineConfig
from weaveinfer.engine.runtime import Engine
from weaveinfer.execution.state import BatchExecution
from weaveinfer.models.qwen.adapter import QwenAdapter
from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.scheduler.policies import Chunk

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")]


def _step(engine, chunks, graph=False):
    manager = engine.hybrid_state
    leases = [manager.try_reserve(c.request_id, c.start + len(c.input_ids)) for c in chunks]
    if graph:
        outputs = engine.graph_manager.forward(chunks)
    else:
        outputs = engine.adapter.forward(chunks, engine.cache, BatchExecution(engine.execution))
    for lease in leases:
        manager.commit(lease)
    return torch.stack(outputs)


def _release(engine):
    manager = engine.hybrid_state
    for key in list(engine.cache.recurrent):
        manager.release(key)
    torch.cuda.synchronize()
    manager.pool.reap()
    manager.assert_invariants()
    assert not engine.cache.used_blocks and not manager.pending
    assert manager.pool.free_slots == manager.pool.capacity
    engine.stop()


@torch.inference_mode()
def test_qwen_graph_buckets_padding_reorder_and_shared_page_guards():
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(344)
    cfg = Qwen3_5TextConfig(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"], pad_token_id=0,
        rope_parameters={"rope_type": "default", "rope_theta": 1e7, "partial_rotary_factor": 0.5,
                         "mrope_section": [2, 1, 1]},
    )
    adapter = QwenAdapter(Qwen3_5ForCausalLM(cfg).cuda().bfloat16(), "cuda:0", attention_backend="triton")
    adapter.tokenizer = object()
    config = EngineConfig(max_model_len=64, kv_block_size=16, kv_num_blocks=64, max_num_seqs=16,
                          attention_backend="triton", hybrid_kernels=True, prefix_cache=True, trace_steps=False)
    eager = Engine(config, adapter)
    graph = Engine(replace(config, cuda_graph=True), adapter)
    try:
        start = [Chunk(str(i), [1, 2, 3, i + 4], 0) for i in range(16)]
        torch.testing.assert_close(_step(eager, start), _step(graph, start))
        initial = graph.graph_manager.staging_addresses(4)
        for n in (1, 2, 3, 5, 9, 16, 3):
            # Exclude slot/page zero whenever padding is present.
            chunks = [Chunk(str(i), [36 + i], eager.hybrid_state.positions[str(i)]) for i in range(15, 15 - n, -1)]
            pool = graph.hybrid_state.pool
            untouched = [pool.conv[0], pool.recurrent[0], graph.cache.k[:, 0], graph.cache.v[:, 0]]
            before = [x.clone() for x in untouched]
            got = _step(graph, chunks, True)
            ref = _step(eager, chunks)
            torch.testing.assert_close(got, ref, atol=0.015, rtol=0.02)
            if n < 16:
                for a, b in zip(before, untouched, strict=True):
                    torch.testing.assert_close(a, b, equal_nan=True, rtol=0, atol=0)
        assert initial == graph.graph_manager.staging_addresses(4)
        assert graph.graph_manager.stats()["captures"] == 5
        assert graph.graph_manager.stats()["replays"] == 7
        assert graph.graph_manager.stats()["padded_slots"] == 12
        graph.cache.retain_block(0)
        with pytest.raises(ValueError, match="invalid hybrid graph"):
            graph.graph_manager.forward([Chunk("0", [1], 5)])
        graph.cache.release_block(0)
        with pytest.raises(ValueError, match="duplicate graph"):
            graph.graph_manager.forward([Chunk("0", [1], 5)] * 2)
    finally:
        _release(eager)
        _release(graph)


def _launch_profile(engines, chunks):
    """Optional Kineto trace. Collect after all timed iterations."""
    from torch.profiler import ProfilerActivity, profile

    for label, engine in engines.items():
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            _step(engine, chunks, label == "graph")
            torch.cuda.synchronize()
        events = prof.events()
        kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA
                   and not e.name.lower().startswith(("memcpy", "memset"))]
        launches = [e for e in events if e.name.startswith(("cudaLaunchKernel", "cuLaunchKernel", "cudaGraphLaunch"))]
        print(engine.config.model, "profile", label, "gpu_kernels", len(kernels), "launch_api_calls", len(launches),
              flush=True)


@pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_SCHEDULER_TESTS") != "1", reason="real weights disabled")
@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_real_qwen_mixed_and_graph(model):
    gc.collect()
    torch.cuda.empty_cache()
    revision = MODEL_REVISIONS[model]
    adapter = QwenAdapter.from_pretrained(model, revision=revision, attention_backend="triton")
    base = EngineConfig(model=model, model_revision=revision, attention_backend="triton", max_num_seqs=4,
                        max_model_len=128, kv_num_blocks=32, trace_steps=False, prefix_cache=True)
    eager = replace(base, hybrid_kernels=True)
    engines = {name: Engine(config, adapter) for name, config in (
        ("native", base), ("serial", replace(base, batched_decode=False)), ("slot", eager), ("graph", replace(eager, cuda_graph=True)))}
    prompts = ["1, 2, 3, 4, 5,", "Monday, Tuesday, Wednesday, Thursday,",
               "The letters of the English alphabet are A, B, C, D, E,"]
    labels = list(engines)
    agreed = {"serial": 0, "slot": 0, "graph": 0}
    cosines = {k: [] for k in agreed}
    vs_serial = {k: [] for k in ("slot", "graph")}
    outliers = {k: [] for k in vs_serial}
    times = {label: [] for label in labels}
    try:
        tokens = {str(i): adapter.tokenizer.encode(p, add_special_tokens=False) for i, p in enumerate(prompts)}
        names = list(tokens)
        chunks = [Chunk(key, tokens[key], 0) for key in names]
        logits = [_step(e, chunks) for e in engines.values()]
        for value in logits[1:]:
            torch.testing.assert_close(value, logits[0], atol=0, rtol=0)
        ids = dict(zip(names, logits[0].argmax(1).tolist(), strict=True))
        # A new suffix mixed with cached rows, then a pure decode graph with
        # a padded fourth row. The new suffix uses a separate, private slot.
        mixed = [Chunk(k, [ids[k]], len(tokens[k])) for k in reversed(names)]
        mixed.append(Chunk("side", [123, 42, 234, 57], 0))
        logits = [_step(e, mixed) for e in engines.values()]
        for value in logits[1:]:
            assert torch.cosine_similarity(value.float(), logits[0].float(), dim=1).amin().item() > 0.99
        for e in engines.values():
            e.hybrid_state.release("side")
        ids = dict(zip(reversed(names), logits[0][:3].argmax(1).tolist(), strict=True))
        for i in range(36):
            order = names[i % 3:] + names[:i % 3]
            chunks = [Chunk(k, [ids[k]], len(tokens[k]) + i + 1) for k in order]
            results = {}
            offset = i % len(labels)
            for label in labels[offset:] + labels[:offset]:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                results[label] = _step(engines[label], chunks, label == "graph")
                end.record()
                end.synchronize()
                if i >= 6:
                    times[label].append(start.elapsed_time(end))
            ref = results["native"]
            ids = dict(zip(order, ref.argmax(1).tolist(), strict=True))
            for label in agreed:
                got = results[label]
                agreed[label] += int((ref.argmax(1) == got.argmax(1)).sum().item())
                cosines[label].append(torch.cosine_similarity(ref.float(), got.float(), dim=1))
                if label != "serial":
                    vs_serial[label].append(torch.cosine_similarity(results["serial"].float(), got.float(), dim=1))
                    for j in range(3):
                        if got[j].argmax() != ref[j].argmax():
                            top = ref[j].float().topk(2)
                            # Do not hide a clearly wrong token in a high aggregate agreement.
                            assert got[j].argmax() in top.indices
                            assert (top.values[0] - top.values[1]).item() <= 0.125
                            print(model, label, "top1 difference", i, order[j], "native", top.indices.tolist(),
                                  "logits", top.values.tolist(), "candidate", got[j].argmax().item(),
                                  "serial", results["serial"][j].argmax().item(), flush=True)
                        if cosines[label][-1][j] < 0.99:
                            assert got[j].argmax() == ref[j].argmax()
                            outliers[label].append((i, order[j], round(cosines[label][-1][j].item(), 6),
                                                    round(cosines["serial"][-1][j].item(), 6),
                                                    round(vs_serial[label][-1][j].item(), 6)))
        print(model, "low_cosine(step,row,native_cos,control_cos,serial_cos)", outliers, flush=True)

        print(model, "paired34", "median_ms", {k: round(median(v), 4) for k, v in times.items()},
              "top1", agreed, "total", 108, "min_cosine", {k: torch.stack(v).amin().item() for k, v in cosines.items()}, flush=True)
        assert engines["graph"].graph_manager.stats()["replays"] == 36
        # BF16 shape sensitivity is measured on the same input and iteration
        # with both existing backends. At a sensitive position require at
        # least the serial reference's similarity AND identical greedy output.
        control = torch.stack(cosines["serial"])
        for label, comparisons in vs_serial.items():
            measured = torch.stack(cosines[label])
            other = torch.stack(comparisons)
            assert torch.all(torch.maximum(measured, other) >= 0.99)
            assert torch.all(measured >= control.clamp(max=0.99))
            assert measured.mean() > 0.999 and agreed[label] >= 105
            e = engines[label]
            assert e.execution.hybrid_kernel_steps == 37 and e.execution.mixed_decode_steps == 1
            for key in names:
                state = e.cache.recurrent[key]
                assert state.slot.owner == key and state.has_previous_state()
                e.hybrid_state.pool.validate(state.slot)
        if os.getenv("WEAVEINFER_PROFILE_34") == "1":
            _launch_profile(engines, [Chunk(k, [ids[k]], len(tokens[k]) + 37) for k in names])
    finally:
        for e in engines.values():
            _release(e)


# This independent fixture exercises different prompts, real state sizes,
# all compiled buckets and nonuniform KV positions, without tuning the path
# or the sampling stream based on the results.
HELD_OUT = (
    "The capital of France is",
    "用一句话解释什么是注意力机制。",
    "def fibonacci(n):\n    ",
    "Translate to Chinese: It is a sunny day.",
    "The first eight prime numbers in ascending order are",
    "Give two examples of renewable energy.",
    "水在标准大气压下的沸点为",
    "Explain how memory bandwidth affects decoding speed.",
    "The chemical formula for water is",
    "List the colors of the rainbow, separated by commas.",
    "Complete the sentence: A quick brown fox",
    "An example of a three-dimensional vector is",
    "One practical use of matrix multiplication is",
    "What is the difference between TCP and UDP?",
    "请写出二分查找的时间复杂度。",
    "Summarize what a scheduler does in a computer system.",
)


@pytest.mark.skipif(os.getenv("WEAVEINFER_RUN_SCHEDULER_TESTS") != "1", reason="real weights disabled")
@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"])
@torch.inference_mode()
def test_real_qwen_all_graph_sizes(model):
    """Stratified timings, full-vocabulary Jensen-Shannon divergence in nats."""
    import json

    gc.collect()
    torch.cuda.empty_cache()
    rev = MODEL_REVISIONS[model]
    adapter = QwenAdapter.from_pretrained(model, revision=rev, attention_backend="triton")
    config = EngineConfig(model=model, model_revision=rev, attention_backend="triton",
                          kv_num_blocks=128, max_num_seqs=16, max_model_len=128, trace_steps=False)
    paths = {
        "native": Engine(config, adapter),
        "slot": Engine(replace(config, hybrid_kernels=True), adapter),
        "graph": Engine(replace(config, hybrid_kernels=True, cuda_graph=True), adapter),
    }
    order = list(paths)
    try:
        ids = [adapter.tokenizer.encode(p, add_special_tokens=False) for p in HELD_OUT]
        names = [str(i) for i in range(len(ids))]
        chunks = [Chunk(name, seq, 0) for name, seq in zip(names, ids, strict=True)]
        initial = [_step(engine, chunks) for engine in paths.values()]
        for current in initial[1:]:
            torch.testing.assert_close(current, initial[0], atol=0, rtol=0)
        next_ids = dict(zip(names, initial[0].argmax(1).tolist(), strict=True))
        for batch in (1, 2, 4, 8, 16):
            times = {k: [] for k in paths}
            stats = {k: [] for k in ("slot", "graph")}
            for i in range(18):
                keys = [names[(7 * j + i) % 16] for j in range(batch)]
                pos = paths["native"].hybrid_state.positions
                rows = [Chunk(key, [next_ids[key]], pos[key]) for key in keys]
                outputs = {}
                shift = i % 3
                for label in order[shift:] + order[:shift]:
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    outputs[label] = _step(paths[label], rows, label == "graph")
                    end.record()
                    end.synchronize()
                    if i >= 3:
                        times[label].append(start.elapsed_time(end))
                left = outputs["native"].float()
                ref = left.argmax(1)
                next_ids.update(dict(zip(keys, ref.tolist(), strict=True)))
                logp = left.log_softmax(1)
                for label, group in stats.items():
                    right = outputs[label].float()
                    logq = right.log_softmax(1)
                    logm = torch.logaddexp(logp, logq) - 0.6931471805599453
                    js = ((logp.exp() * (logp - logm) + logq.exp() * (logq - logm)).sum(1) * 0.5).clamp_min(0)
                    group.append(torch.stack(((right.argmax(1) == ref).float(), js,
                                              torch.cosine_similarity(left, right, dim=1)), dim=1))
            report = {"model": model, "batch": batch, "rows": batch * 18, "timed_steps": 15,
                      **{k + "_ms": median(t) for k, t in times.items()}}
            for label, group in stats.items():
                values = torch.cat(group)
                assert torch.isfinite(values).all()
                report[label + "_top1"] = int(values[:, 0].sum().item())
                report[label + "_js_mean"] = values[:, 1].mean().item()
                report[label + "_js_max"] = values[:, 1].amax().item()
                report[label + "_cos_mean"] = values[:, 2].mean().item()
            print("DECODE34", json.dumps(report), flush=True)
            for label in stats:
                assert report[label + "_cos_mean"] > 0.99
                assert report[label + "_js_mean"] < 0.02
        assert paths["graph"].graph_manager.stats()["replays"] == 90
        assert paths["graph"].graph_manager.stats()["captures"] == 5
    finally:
        for engine in paths.values():
            _release(engine)
