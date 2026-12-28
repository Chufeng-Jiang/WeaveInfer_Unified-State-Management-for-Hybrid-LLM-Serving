# FlexEngine 5.0

FlexEngine serves one text decoder on one GPU. It implements continuous batching, paged attention, hybrid recurrent state, sampling, request cancellation and an OpenAI-compatible completions endpoint with SSE streaming. The runtime loads pinned model weights and supports native and Triton execution.

[实验记录](docs/experiments/README.zh-CN.md) · [Experiment history](docs/experiments/README.md) · [Quick start in Chinese](docs/QUICK_START_CN.md) · [Architecture and 5.0 migration](docs/ARCHITECTURE.md) · [Benchmark guide](benchmarks/configs/README.md) · [RTX 5090 results for 4.2](docs/experiments/archive/RTX5090_phase1/README.md)

## Model coverage

| Model IDs | Decoder | Prefix reuse | CUDA Graph |
|---|---|---|---|
| `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | Paged full attention | KV pages | Decode |
| `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` | Gated DeltaNet and gated attention | KV and state | Opt-in decode |
| `allenai/Olmo-Hybrid-7B` | DeltaNet and full attention | KV and state | Opt-in decode |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | Mamba-2, GQA and MLP | KV and state | Opt-in decode |

The [revision registry](src/models/revisions.py) also pins Qwen2.5 checkpoints for earlier parity workloads. The [adapter registry](src/models/registry.py) selects the text decoder from the model configuration with remote code disabled.

## Start a server

Use Linux, Python 3.10 or later and a CUDA build of PyTorch compatible with the GPU. Install from the repository root. The optional FlashInfer backend also requires the `flashinfer` extra.

```bash
python -m pip install -e '.[dev,triton]'
flexengine check-env
flexengine serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 4 --hybrid-state-slots 4 \
  --prefill-chunk-size 256 --token-budget 512 --trace-dir results/first-trace
```

The first launch needs access to the pinned weights or a populated Hugging Face cache. From another terminal, check worker readiness and stream a completion.

```bash
curl -fsS http://127.0.0.1:8080/readyz
curl -N http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

`GET /healthz` includes worker state, scheduler and cache counters, and trace errors. `GET /metrics` exports Prometheus metrics. Use `DELETE /v1/requests/{request_id}` to cancel an active request. The API returns HTTP 429 on a full admission queue and HTTP 503 when the worker is unavailable. A failed trace write disables further writes and leaves inference running. Discard incomplete traces when comparing runs.

## Runtime options

The default is Qwen3-4B in BF16. See [EngineConfig](src/core/config.py) and `flexengine serve --help` for defaults and constraints.

- **Scheduling**. Use `--policy auto` for policy switching, `state_aware` for deadline planning or `memory_aware` for pressure-sensitive scheduling. Prefill chunk size and the token budget set hard ceilings. The estimator separates cold steps from steady-state observations. Use `--cost-microbench` for hardware calibration or `--cost-profile DIR` for a compatible trace. Write new traces to a different directory.
- **Execution**. Attention backends include materialized, blockwise, Triton and FlashInfer. Hybrid kernels use pooled slots with Triton attention. Selective LM Head skips rows that will not sample. `--cuda-graph` enables eligible decode replay. Hybrid capture supports buckets 1, 2, 4, 8 and 16. Use eager execution when debugging.
- **Numerics**. Qwen3.5 packed prefill is opt-in. With `--packed-numerics auto`, 4B uses grouped projections and 9B uses the fast path. Batch shapes and arithmetic order can change greedy choices. See the [4.2 numerical study](docs/experiments/archive/FLEXENGINE_4_2_CN.md).
- **Checkpoints**. For hybrid models, exact block-aligned prefixes reference resident KV pages and private convolution and recurrent snapshots. `--cold-slots 4 --cold-dtype fp32 --cold-prefetch` enables host offload and restore staging. BF16 and INT8 recurrent compression can change output. Account for both pinned host memory and GPU staging buffers.

Example accelerated configuration for a 9B model on a suitably sized GPU

```bash
flexengine serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-9B \
  --policy auto --attention triton --cost-microbench --cuda-graph --hybrid-kernels \
  --packed-prefill --prefix-cache --checkpoint-policy adaptive --checkpoint-slots 4 \
  --checkpoint-interval 64 --cold-slots 4 --max-num-seqs 16 --hybrid-state-slots 16 \
  --max-model-len 2048 --num-blocks 2048 --prefill-chunk-size 256 --token-budget 512
```

## Benchmarking

Inspect the [phase-one plan](benchmarks/configs/phase1.json) without loading models or starting servers.

```bash
flexengine benchmark run --config benchmarks/configs/phase1.json --dry-run
```

The plan pairs 128/32, 512/128 and 2048/128 at concurrency 1, 4, 8 and 16. Seven models and three engines yield 252 planned configurations. Follow the [run, resume, validate and report workflow](benchmarks/configs/README.md) for actual measurements. Keep each run ID separate. The single-round matrix and the repeated production suite share the same workload, server launcher and request accounting.

For an already running server, use the explicit replay command.

```bash
flexengine benchmark replay --url http://127.0.0.1:8080/v1/completions \
  --model Qwen/Qwen3.5-4B --requests 20 --concurrency 2 --workload w1 \
  --max-output-tokens 32 --output results/client
```

For repeated measurements with independent server launches, create a small production plan first.

```bash
flexengine production plan --engine flexengine --model Qwen/Qwen3.5-4B \
  --concurrency 4 --input-length 128 --output-length 32 --prefix-share 50 \
  --arrival burst --pressure low --requests 16 --repeats 3 --smoke --output results/example.jsonl
flexengine suite results/example.jsonl --smoke --output results/example --rate 8
flexengine production analyze results/example --output results/example-report
```

Use `flexengine compare-versions --help` to compare explicit source checkouts and `flexengine soak --help` for lifecycle stress tests. See [profiling](docs/PROFILING.md) for trace collection. SSE text gaps can span multiple tokens. Keep them separate from server-side token intervals.

## Verification

```bash
ruff check src scripts tests
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -m pytest -q -m 'not gpu'
# Full suite on one CUDA GPU with the test weights and FlashInfer installed
bash scripts/test_all.sh -q
```

The [full test launcher](scripts/test_all.sh) enables real-weight, hybrid, Qwen3, cross-architecture, scheduler and cold-state quality checks. Review the skip count when verifying a new machine. The [manually triggered CPU workflow](.github/workflows/ci.yml) also builds and installs the wheel and tests its entry points outside the checkout.

## Experiment history

[English](docs/experiments/README.md) · [中文](docs/experiments/README.zh-CN.md)

Both editions cover the goals, changes and measurements for each milestone from Qwen2.5 to 5.0. The [archive](docs/experiments/archive/) retains detailed protocols, CSV tables and the [4.2 cross-engine dashboard](docs/experiments/archive/RTX5090_phase1/dashboard.html). The [5.0 test report](TEST_RESULTS.txt) covers functional validation.

This repository targets controlled single-GPU systems experiments. Keep the service on a trusted network. It implements text completions only and does not include multi-GPU serving, authentication or a production gateway.
