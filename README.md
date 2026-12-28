# FlexEngine 4.2.0

FlexEngine serves text on one GPU. Its runtime owns batching, token sampling, paged attention, hybrid state, cancellation and replay. It loads pinned Transformers weights and supports native and Triton decode paths for DeltaNet and Mamba-2. Each server process runs one model.

[4.2 decode and numerical checks vs 4.1 (中文)](docs/FLEXENGINE_4_2_CN.md) · [4.1 high-load and mixed-batch results vs 4.0 (中文)](docs/FLEXENGINE_4_1_CN.md) · [4.0 benchmarks and 3.5 cache validation on RTX 5090 (中文)](docs/FLEXENGINE_4_0_CN.md) · [Measured configurations](docs/RTX5090_4_0/runs.csv) · [3.4 vs 3.3.2 vs 3.3.1 on RTX 5090 (中文)](docs/FLEXENGINE_3_4_CN.md) · [3.3.1 vs 3.3 vs 3.2 on RTX 5090 (中文)](docs/FLEXENGINE_3_3_1_CN.md) · [3.3 vs 3.2 (中文)](docs/FLEXENGINE_3_3_CN.md) · [3.2 validation (中文)](docs/FLEXENGINE_3_2_CN.md) · [Architecture and experiment plan (中文)](docs/FLEXENGINE_HYBRID_SERVING_PLAN_CN.md) · [Model revisions](src/flexengine/inference/models/revisions.py)

| Model IDs | Decoder | Prefix reuse | CUDA Graph |
|---|---|---|---|
| `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | Paged full attention | KV pages | Decode |
| `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` | Gated DeltaNet and gated attention | KV and state | Opt-in decode |
| `allenai/Olmo-Hybrid-7B` | DeltaNet and full attention | KV and state | Opt-in decode |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | Mamba-2, GQA and MLP | KV and state | Opt-in decode |

## Quick start

Install a CUDA-enabled PyTorch build and run `python -m pip install -e '.[dev,triton]'` in the project environment. Start one server on a free port.

```bash
flexengine serve --model Qwen/Qwen3.5-4B --port 8080 --attention triton \
  --no-cuda-graph --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 32 --prefill-chunk-size 32 --policy state_aware \
  --max-num-seqs 2 --hybrid-state-slots 2 --trace-dir results/first-trace
```

```bash
curl http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0}'
curl http://127.0.0.1:8080/healthz
```

The default model is Qwen3-4B in BF16. Dense models also support `--cuda-graph`. Hybrid decoders require torch RMSNorm. They can run with PyTorch fallback mixers when optional linear kernels are missing. The pool reserves fixed-size convolution and FP32 recurrent slots. Prefix caching saves a private copy of each snapshot alongside immutable KV page references. The reference backend uses per-request DynamicCache with prefix reuse disabled.

`state_aware` budgets prefill chunks against decode deadlines, KV headroom and expected replay time. It calibrates a cost profile per engine and falls back to decode-first ordering when predictions repeatedly underestimate measured steps. To reuse an earlier calibration, supply `--cost-profile results/first-trace` and write new traces to a different directory.

### Qwen3.5 numerical controls in 4.2

Standalone servers can enable `--packed-prefill` with the flags below. With the default `--packed-numerics auto`, Qwen3.5-4B keeps per-request BF16 projections and single-sequence recurrent solves. Matching prefill rows share convolution and attention. Qwen3.5-9B retains the 4.1 packed path. Use `--packed-numerics grouped` or `--packed-numerics fast` to override this choice. The grouped path improved Top-1 agreement and reduced HTTP throughput in the [local 4B test](docs/FLEXENGINE_4_2_CN.md). The fast path can change token choices.

### Packed Qwen3.5 prefill and decode in 4.1

```bash
flexengine serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-9B \
  --policy auto --attention triton --cost-microbench --cuda-graph --hybrid-kernels \
  --packed-prefill --prefix-cache --checkpoint-policy adaptive --checkpoint-slots 4 \
  --checkpoint-interval 64 --cold-slots 4 --max-num-seqs 16 --hybrid-state-slots 16 \
  --max-model-len 2048 --num-blocks 2048 --prefill-chunk-size 256 --token-budget 512
```

The 4.1 suite enables `--packed-prefill` for Qwen3.5. Standalone servers opt in explicitly. The packed path shares projection weights and processes variable-length sequences in private state slots. It requires CUDA, Triton, the pooled hybrid backend, batched decode and hybrid kernels. It applies to steps with multiple tokens in at least one row, up to 4,096 new tokens total and positions below 2,048. Longer contexts use the original path. Pure decode can still replay CUDA Graphs. Inspect `packed_prefill_steps` in health or trace data.

Use `--no-packed-prefill` to disable this execution path. BF16 rounding can change token choices. The [4.1 report](docs/FLEXENGINE_4_1_CN.md) covers matched requests and isolated kernel timings, including numerical differences. To reproduce a full 4.0 baseline use the frozen source at `115be43`.

### Tiered hybrid checkpoints in 3.5

For a pooled hybrid decoder, append `--cold-slots 4 --cold-dtype fp32 --cold-prefetch` to the accelerated server command below. Set `--cold-slots 0` (the server default) to keep snapshots on the GPU. The radix index matches exact block-aligned prefixes and tracks shared KV references. CPU offload moves only convolution and recurrent state. KV blocks remain resident. A separate CUDA stream stages up to two predicted restores. Use `--no-cold-prefetch` for on-demand reads.

FP32 is the lossless baseline in the [restore tests](docs/RTX5090_4_0/compression.csv). BF16 and INT8 cold recurrent states are experimental. Both changed greedy choices on Qwen3.5. Count the GPU staging area and pinned host memory when sizing the cache.

### Single-GPU benchmark suite in 4.0

Create a small plan and let the suite launch and tear down a dedicated loopback server. Use an unused output directory and a free port.

```bash
flexengine production plan --engine flex4 --model Qwen/Qwen3.5-4B \
  --concurrency 4 --input-length 128 --output-length 32 --prefix-share 50 \
  --arrival burst --pressure low --requests 16 --repeats 3 --smoke --output results/example.jsonl
flexengine suite results/example.jsonl --smoke --output results/example --rate 8
flexengine production analyze results/example --output results/example-report
```

Formal plans default to 1,000 requests per round and three independent server launches per configuration. Remove both `--smoke` flags and the short sample size to use those defaults. Use `--resume` for unchanged plans and sources. The suite enables four FP32 cold slots on FlexEngine 4.x hybrid servers. The `flex4` label selects the installed 4.x version and each run records its exact server version. See the [RTX 5090 report](docs/FLEXENGINE_4_0_CN.md) for model revisions, independent 4B and 9B trials, shorter vLLM and SGLang comparisons, pressure tests and `flexengine soak`. The full Cartesian product is a capacity plan. Only the groups in the report have been measured.

### Hybrid decode in 3.4 and cost calibration in 3.3.2

For the accelerated path used in the RTX 5090 comparison, run one BF16 model per server. The 9B model uses the same options.

```bash
flexengine serve --model Qwen/Qwen3.5-4B --port 8080 --attention triton \
  --policy auto --cost-microbench --batched-decode --hybrid-kernels --cuda-graph \
  --selective-lm-head --hybrid-state-backend pool --prefix-cache \
  --checkpoint-policy adaptive --checkpoint-interval 64 --checkpoint-slots 4 \
  --prefill-chunk-size 256 --max-num-seqs 8 --hybrid-state-slots 8 \
  --token-budget 512 --block-size 16 --num-blocks 256
```

- 3.3.2 estimates attention, linear mixers, MLP, state traffic and overhead separately and calibrates their sum against step time. `--cost-microbench` optionally measures CUDA copy and GEMM rates at startup. Rebuild profiles when changing execution paths.
- 3.4 skips the vocabulary projection on intermediate chunks by default. Use `--no-selective-lm-head` for a full projection. With pooled state, Triton attention and CUDA, `--hybrid-kernels` enables direct slot updates for cached rows. Prefill uses native mixers.
- `--cuda-graph` opts into pure decode replay with active masks, dynamic slot IDs and block tables. It captures buckets up to the configured capacity rounded up to 1, 2, 4, 8 or 16. Mixed steps and larger batches run eagerly. Graphs may evaluate padded projection rows and increase the memory footprint.
- Use `--no-cuda-graph` for eager kernels. Disable both graphs and hybrid kernels for native mixers. The default policy remains `fcfs`. BF16 output tokens can differ across batch shapes and backends, especially for nearly tied logits.

See the [measurement protocol and reproduction commands](docs/FLEXENGINE_3_4_CN.md), [pooled results](docs/RTX5090_3_4.csv), [all trials](docs/RTX5090_3_4_runs.csv) and [fixed-batch decode results](docs/RTX5090_3_4_decode.csv). To reproduce 3.4, use the source at `9a546c9` or supply that tree with `--baseline-34`. For older runs, pass explicit source trees and variants such as `--baseline "$BASELINE" --baseline-33 "$BASELINE33" --baseline-331 "$BASELINE331" --variants v32_state_aware v33_auto v331_auto`.

### Qwen3.5 scheduling and decode in 3.3.1

On CUDA with Triton, hybrid Qwen batches cached single-token rows at the front of a step. They share a paged attention launch and a DeltaNet call per applicable layer, including when the step also contains prefill. Each layer gathers private state in request order and writes the updated rows back to the same slots. The suffix remains request-local. Use `--no-batched-decode` for the serial execution path. BF16 rounding can change with batch shape.

With `--policy auto`, smaller Qwen3.5 decoders (up to 12 GiB of text weights) prioritize queued prefill earlier. Old or repeatedly deferred prefills can reserve up to 64 spare tokens on these models, or 32 on larger Qwen3.5 models, when decode slack exceeds half the ITL target. The token budget, chunk size and available pages still bound each step. When at least two decodes are active, the planner adds a confidence-weighted time margin before admitting a third or later prefill, since each prefill runs a separate mixer pass. The P95 estimator uses per-operation residuals for sparse buckets and limits stale high estimates after service times fall.

```bash
flexengine serve --model Qwen/Qwen3.5-4B --port 8080 --attention triton \
  --no-cuda-graph --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --checkpoint-slots 4 --prefill-chunk-size 256 \
  --max-num-seqs 4 --hybrid-state-slots 4 --token-budget 512 --num-blocks 256
```

The health response and step logs include model profile, prefill reservation counters, batched and mixed decode counts, and calibration errors. Use a fresh profile after changing the decode path. [Three-version results and reproduction commands](docs/FLEXENGINE_3_3_1_CN.md) cover two request rates and a longer eight-slot workload.

### Adaptive scheduling

Use `--policy auto` for automatic switching, `--policy state_aware` to keep the deadline planner active, or `--policy memory_aware` for KV pressure. Existing deployments keep their configured policy. `--prefill-chunk-size` and `--token-budget` are hard ceilings. To allow large chunks with no active decoders, set both high enough, for example 512 each. The planner shrinks chunks when decoders have less time left and defers nonurgent prefill when P95 exceeds the next deadline.

The V2 estimator excludes the first prefill, decode and mixed executions from steady-state training. Health and step traces expose confidence, P50, P95, active policy, switch counts and chunk sizes. The controller defaults to an eight-step window and four-step minimum dwell. A deadline emergency or a cost fallback can override the dwell.

```bash
FLEX_RUN_SCHEDULER_TESTS=1 python -m pytest -q -s tests/gpu/test_scheduler_v33.py tests/gpu/test_batched_qwen331.py
# Compare 3.2.0 and 3.3.0 against the current eager and graph paths.
flexengine compare-versions --baseline "$BASELINE" --baseline-33 "$BASELINE33" --output results/paired
flexengine analyze-versions results/paired
```

## Verification

Stop any manual server on the selected port before running the matrix. The cross-architecture test uses one warmup and six measured requests per model and policy. The report distinguishes arrival-window goodput from throughput including drain time. The small trace checks functionality and does not establish sustained capacity.

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q -m 'not gpu'
FLEX_RUN_QWEN3_TESTS=1 FLEX_RUN_HYBRID_TESTS=1 FLEX_RUN_CROSS_ARCH_TESTS=1 \
  python -m pytest -q -s tests/gpu/test_qwen3.py tests/gpu/test_hybrid_state.py tests/gpu/test_cross_architecture.py
flexengine cross-arch --output results/cross-arch --port 8080
```

For the earlier four-model Qwen comparison use `FLEX_BENCH_PORT=8080 flexengine-run-proposal --matrix data/config/qwen3_matrix.json --output results/qwen3 --experiments E1`.

E1 covers four models at concurrency 1, 2, 4 and 8. E2 through E6 use Qwen3-4B (47 configurations total). Both experiment runners launch their own service. Stop any manual server on the selected port first. `FLEX_BENCH_PORT` defaults to 8000. Startup has a 300-second deadline. Each experiment directory includes a fingerprint of its model revision, settings and workload. Resume requires a matching completion marker and client artifacts. Historical directories are preserved.

All policies enforce `--prefill-chunk-size` per request and `--token-budget` across each step. With equal limits, adaptive currently uses the same ordering as decode_first. The E3 sweep sets the chunk cap to the budget unless overridden. Under KV pressure the engine first tries to release idle cache references. Hybrid eviction accounts for shared pages.

The historical Qwen2.5 matrices and measurements below remain available. Set FLEX_DTYPE=float16 for standalone reproduction of historical FP16 runs.

## Original Qwen2.5 validation

The complete Proposal was implemented and validated on an NVIDIA GeForce RTX 3080 Ti Laptop GPU with 16 GiB under WSL2. This is research software: it is auditable and reproducible, but it is not a hardened public inference service.

## Project status

| Area | Implemented evidence |
|---|---|
| Models | Custom Qwen2.5 0.5B/1.5B decoder forward, RoPE, GQA, FP16 official-weight parity |
| Scheduling | FCFS, decode-first with overdue-prefill fairness, heuristic SLO-aware, token-budget chunked prefill |
| Batching | Continuous multi-request batching with per-request state and RNG |
| KV memory | Physical paged K/V tensors, block tables, reclamation, recompute preemption, true reference counts |
| Prefix cache | Exact-token longest complete-block match, immutable shared pages, divergent private tails, bounded LRU |
| Attention | Materialized SDPA reference, blockwise online softmax, fused Triton single-token paged decode |
| CUDA Graph | Engine-integrated 1/2/4/8 decode buckets, upward padding, masks, stable staging, eager fallback |
| Generation | Greedy, temperature, top-k, streaming text, deterministic per-request seeds |
| API | FastAPI, OpenAI-style `/v1/completions`, SSE, disconnect/explicit cancellation, 429 backpressure |
| Observability | JSONL, CUDA Events, NVTX, Prometheus, Nsight Systems and Nsight Compute artifacts |
| Experiments | Controlled E1-E6 matrix, 39 configurations × 3 successful repetitions, raw and aggregate reports |
| Baseline | Isolated vLLM 0.33.0 comparison using the exact saved request trace |

## Architecture

```text
HTTP/SSE clients
      |
      v
FastAPI admission and cancellation
      |
      v
Request state machine ----> FCFS / Decode-first / SLO-aware scheduler
      |                                  |
      |                         token-budget step plan
      v                                  v
Prefix lookup/attach ----------> single GPU worker
                                      |
                    +-----------------+-----------------+
                    |                                   |
              chunked prefill                    one-token decode
                    |                                   |
             eager custom Qwen2            eager or CUDA Graph 1/2/4/8
                    |                                   |
                    +---------------+-------------------+
                                    |
                       Paged KV allocator/block tables
                                    |
             materialized SDPA / blockwise / fused Triton attention
                                    |
                         sampler -> SSE token events
                                    |
                  JSONL + Prometheus + NVTX + CUDA Events
```

The GPU worker is the sole owner of model execution. HTTP threads communicate through thread-safe request queues. Every physical KV block has an exact reference count composed of request-table and prefix-index ownership. Cache eviction and request cancellation release only their own references.

### Source map

```text
src/flexengine/
  engine/
    config.py, runtime.py            configuration and continuous batching
    scheduler/, kv_cache/            scheduling and paged memory
    execution/, sampling/            graph replay and token sampling
  inference/
    models/                           Qwen, OLMo Hybrid and Nemotron adapters
    attention/                        paged attention backends
    kernels/                          Triton kernels
  serving/
    api/                              FastAPI, SSE and cancellation
    cli/                              unified command dispatch
  operations/
    observability/                    metrics, tracing and NVTX
    tooling/                          environment inspection and export
  research/
    benchmark/                        workload replay, baselines and statistics
    profiling/                        Nsight, PyTorch and kernel profiling
    experiments/                      experiment matrices and orchestration
    analysis/                         aggregation, plots and result auditing
tests/                                CPU, integration and real-GPU correctness
data/config/                          experiment configuration
data/environment/                     reproducible environment snapshots
logs/                                 service logs
results/                              JSONL, CSV, plots and profiler artifacts
```

## Historical Qwen2.5 environment

Exact exports: [`data/environment/system.json`](data/environment/system.json), [`data/environment/requirements-flexengine.txt`](data/environment/requirements-flexengine.txt), and [`data/environment/requirements-vllm.txt`](data/environment/requirements-vllm.txt).

| Component | Validated value |
|---|---|
| OS | WSL2 Ubuntu, Linux 6.18.33.2, glibc 2.35 |
| GPU | NVIDIA GeForce RTX 3080 Ti Laptop GPU, 16,384 MiB, compute capability 8.6 |
| Driver | 610.60 |
| Python | 3.13.5 (FlexEngine); 3.12.2 (isolated vLLM) |
| PyTorch | 2.15.0+cu132 |
| CUDA / cuDNN | 13.2 / 9.26.0 |
| Transformers / Triton | 5.22.2 / 3.9.0 |
| vLLM baseline | 0.33.0 with PyTorch 2.14.0+cu132 |

Pinned model snapshots:

- Qwen2.5-0.5B-Instruct: `7ae557604adf67be50417f59c2c2f167def9a775`
- Qwen2.5-1.5B-Instruct: `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`

Regenerate the exports:

```bash
flexengine export-env
```

## Installation

Run inside WSL2 Ubuntu or Linux with a compatible NVIDIA driver:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'

nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
flexengine check-env --device cuda:0
```

For the exact validated package set, install `data/environment/requirements-flexengine.txt` into a fresh environment, then install this project editable.

### Docker

The example Dockerfile uses the older PyTorch 2.5.1 CUDA 12.4 base image. The RTX 5090 study used a native environment with PyTorch 2.14.1+cu130. Check the base image against your GPU before building.

```bash
docker build -t flexengine:4.2.0 .
docker run --rm --gpus all -p 8000:8000 \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  flexengine:4.2.0
```

## Correctness and test reproduction

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q
# Validated after source-layout refactor: 103 passed, 4 skipped

python -m ruff check src scripts tests
# Validated: All checks passed
```

Official 0.5B full GPU suite:

```bash
FLEX_RUN_REAL_MODEL_TESTS=1 \
FLEX_MODEL=Qwen/Qwen2.5-0.5B-Instruct \
python -m pytest -q tests/gpu -s
# Validated: 14 passed
```

Official 1.5B parity and complete generation/KV reclamation:

```bash
FLEX_RUN_REAL_MODEL_TESTS=1 \
FLEX_MODEL=Qwen/Qwen2.5-1.5B-Instruct \
python -m pytest -q \
  tests/gpu/test_hf_parity.py::test_real_qwen_optional \
  tests/gpu/test_real_generation.py::test_official_qwen_completes_text_generation_and_reclaims_kv -s
# Validated: 2 passed
```

| Model | Generated continuation | Peak allocated | Peak reserved |
|---|---|---:|---:|
| 0.5B | ` Paris. It is the largest city in` | 1,017,782,272 B | 1,128,267,776 B |
| 1.5B | ` Paris. The capital of France is also` | 3,126,618,112 B | 3,401,580,544 B |

## Start and validate the service

Terminal A:

```bash
source .venv/bin/activate
PYTORCH_ALLOC_CONF=expandable_segments:True \
flexengine serve \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --model-revision 7ae557604adf67be50417f59c2c2f167def9a775 \
  --policy decode_first --attention triton \
  --prefix-cache --cuda-graph \
  --trace-dir results/local
```

Terminal B:

```bash
curl -s http://127.0.0.1:8000/healthz
curl -s http://127.0.0.1:8000/metrics
```

Streaming request:

```bash
curl -N http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"Explain continuous batching.","max_tokens":32,"temperature":0,"stream":true}'
```

The server listens on localhost and has no authentication or TLS. Do not expose it directly to the public Internet.

## Configuration

Use `flexengine serve --help`. Important environment variables:

| Variable | Default | Meaning |
|---|---:|---|
| `FLEX_MODEL` | Qwen/Qwen3-4B | official model ID |
| `FLEX_MODEL_REVISION` | model pin | override the HF commit SHA |
| `FLEX_DEVICE` / `FLEX_DTYPE` | `cuda:0` / `bfloat16` | device and dtype |
| `FLEX_MAX_MODEL_LEN` | 2048 | prompt plus output limit |
| `FLEX_MAX_NUM_SEQS` | 8 | active sequence limit |
| `FLEX_MAX_NUM_BATCHED_TOKENS` | 128 | scheduler step budget |
| `FLEX_KV_BLOCK_SIZE` / `FLEX_KV_NUM_BLOCKS` | 16 / 1024 | page geometry |
| `FLEX_SCHEDULER_POLICY` | `fcfs` | `fcfs`, `decode_first`, `slo_aware`, `adaptive`, `state_aware`, `memory_aware`, `auto` |
| `FLEX_POLICY_WINDOW` / `FLEX_POLICY_MIN_DWELL` | 8 / 4 | smoothing and minimum residency in steps |
| `FLEX_TTFT_SLO_MS` / `FLEX_ITL_SLO_MS` | 2000 / 200 | first-token and inter-token deadlines |
| `FLEX_ATTENTION_BACKEND` | `blockwise` | `materialized`, `blockwise`, `triton` |
| `FLEX_PREFIX_CACHE` | false | shared-prefix KV reuse |
| `FLEX_PREFIX_CACHE_MAX_ENTRIES` | 128 | prefix LRU bound |
| `FLEX_HYBRID_STATE_BACKEND` | pool | `pool` or `reference` |
| `FLEX_HYBRID_STATE_SLOTS` | 0 | 0 follows the active sequence limit |
| `FLEX_HYBRID_CACHE_BUDGET_MIB` | 0 | positive values cap combined KV and linear storage at startup |
| `FLEX_CHECKPOINT_POLICY` | adaptive | `adaptive` or `fixed` when hybrid prefix caching is enabled |
| `FLEX_CHECKPOINT_SLOTS` / `FLEX_CHECKPOINT_INTERVAL` | 4 / 128 | snapshot capacity and page-aligned interval in tokens |
| `FLEX_COST_PROFILE` | empty | compatible engine trace directory for offline calibration |
| `FLEX_BATCHED_DECODE` | true | Batch cached Qwen3.5 rows on CUDA with Triton |
| `FLEX_CUDA_GRAPH` | false | engine decode graph replay |
| `FLEX_TRACE_DIR` | empty | raw server trace directory |

KV bytes = `2 × layers × blocks × block_size × kv_heads × head_dim × dtype_bytes`.

## Formal benchmark methodology

The audited matrix contains 39 controlled E1-E6 configurations. Each has three successful repetitions; every repetition uses eight requests, fixed seed, saved request trace, matrix-defined concurrency, and at most 32 output tokens. Total: 936/936 completed formal requests.

Artifacts:

- `results/proposal_20261108/E*/...`
- `results/proposal_20261108/aggregate.csv`
- `results/proposal_20261108/REPORT.md`
- `data/config/proposal_matrix.json`

Reproduce and audit:

```bash
flexengine run-proposal --repetitions 3 --requests 8 \
  --max-output-tokens 32 --output results/proposal_20261108
flexengine analyze-proposal \
  --input results/proposal_20261108 --repetitions 3
python -m flexengine.research.analysis.audit \
  --input results/proposal_20261108 \
  --configurations 39 --repetitions 3 --requests 8
# Validated: 39 configurations, 936 completed requests, errors: []
```

TTFT is the first non-empty SSE text event. SSE inter-event p95 is not exact token-level ITL because events can merge or omit token pieces; exact server token timestamps remain in `requests.jsonl`. Values below are mean ± sample standard deviation where shown.

## Selected benchmark results

| Experiment | Configuration | Requests/s | TTFT p95 ms | SSE event p95 ms |
|---|---|---:|---:|---:|
| E1 | 0.5B, concurrency 1 | 0.671 ± 0.050 | 188.5 | 58.0 |
| E1 | 0.5B, concurrency 4 | 1.054 ± 0.058 | 743.3 | 137.0 |
| E1 | 0.5B, concurrency 8 | 1.112 ± 0.006 | 1423.9 | 242.4 |
| E1 | 1.5B, concurrency 4 | 0.925 ± 0.013 | 682.8 | 145.6 |
| E2 | W4 FCFS | 0.892 ± 0.039 | 1661.4 | 157.9 |
| E2 | W4 decode-first | 0.898 ± 0.019 | 1779.0 | 148.1 |
| E2 | W4 SLO-aware | 0.965 ± 0.015 | 1585.5 | 128.3 |
| E3 | token budget 64 | 0.801 ± 0.029 | 2578.4 | 146.7 |
| E3 | token budget 512 | 1.034 ± 0.024 | 763.7 | 136.6 |
| E4 | block 16, blockwise | 0.180 ± 0.010 | 3369.8 | 825.4 |
| E4 | block 16, materialized | 1.016 ± 0.045 | 572.4 | 157.0 |
| E4 | block 16, Triton | 0.946 ± 0.326 | 1497.3 | 350.3 |
| E5 | 75% shared prefix, cache off | 1.021 ± 0.040 | 948.8 | 135.0 |
| E5 | 75% shared prefix, cache on | 1.052 ± 0.021 | 790.5 | 140.5 |
| E6 | materialized, graph off | 1.108 ± 0.030 | 540.0 | 123.5 |
| E6 | materialized, graph on | 3.034 ± 0.600 | 667.5 | 85.6 |
| E6 | Triton, graph off | 1.132 ± 0.071 | 1225.2 | 175.3 |
| E6 | Triton, graph on | 2.645 ± 0.640 | 1260.4 | 120.3 |

CUDA Graph improved materialized end-to-end request throughput by 2.74× in E6. The fused Triton microbenchmark at 512 context tokens measured 0.537 ms/call versus 33.662 ms/call for Python blockwise (about 62.7×). End-to-end Triton includes cold compilation and other engine costs; the first cold-compile trial is retained in mean/stdev.

## vLLM matched baseline

vLLM runs in `.venv-vllm`, never in FlexEngine's environment. It uses vLLM 0.33.0, FP16, max length 2048, greedy parameters, concurrency 4, eight requests, 32 output tokens, seed 42, neutral `--generation-config vllm`, and the exact saved W1 trace.

| Engine | Requests/s | TTFT p95 ms | SSE event p95 ms | Completed |
|---|---:|---:|---:|---:|
| FlexEngine E1 0.5B c4 | 1.054 ± 0.058 | 743.3 | 137.0 | 24/24 |
| vLLM 0.33.0 | 14.779 ± 1.209 | 131.2 ± 111.9 | 14.6 ± 7.9 | 24/24 |

See `src/flexengine/research/benchmark/baselines/vllm/README.md`; raw summaries are in `results/vllm_20261109/`. This quantifies the gap to a production engine; it is not a claim that FlexEngine outperforms vLLM.

## Profiling reproduction

See `docs/NSIGHT_BASELINE.md` for the full report and commands.

```bash
nsys profile --force-overwrite=true --trace=cuda,nvtx,osrt --sample=none \
  --stats=true -o results/profiling/nsys_baseline \
  python -m flexengine.research.profiling.engine --steps 8 --batch-size 2 \
  --attention blockwise --trace-dir results/profiling/trace_baseline

/usr/local/cuda/bin/ncu --set basic --nvtx \
  --nvtx-include attention_profile/ --force-overwrite \
  -o results/profiling/ncu_triton \
  python -m flexengine.research.profiling.kernel \
  --backend triton --seq-len 512 --iters 1
```

Captured artifacts include `nsys_baseline.nsys-rep`, `ncu_blockwise.ncu-rep`, and `ncu_triton.ncu-rep`. Nsight recorded 24,318 kernel launches in the short blockwise baseline, motivating graph replay and fused attention.

## Guides

- `docs/FLEXENGINE_4_1_CN.md` — high-load comparison and packed Qwen3.5 prefill
- `docs/FLEXENGINE_4_0_CN.md` — RTX 5090 setup, tiered checkpoints and benchmark reproduction
- `docs/QUICK_START_CN.md` — historical RTX 3080 Ti quick start
- `docs/ARCHITECTURE.md` — architecture notes
- `docs/NSIGHT_BASELINE.md` — profiling report
- `docs/FINAL_REPORT.md` — completed Proposal report
- `docs/DOD_STATUS.md` — requirement audit
- `docs/PROPOSAL_2_0.md` — original Proposal

## Limitations

- Single GPU only; no tensor/pipeline parallelism, NCCL, speculative decoding, weight quantization, or production security layer.
- SLO-aware is a research heuristic, not an optimal controller.
- The Triton kernel specializes power-of-two sequence buckets; first use pays compilation cost.
- Prefix reuse shares complete immutable blocks and re-executes at least the final prompt token because cached KV does not contain prompt-final logits.
- CUDA Graph uses a masked full-context static path; graph memory/context trade-offs remain visible in telemetry.
- The formal matrix is deliberately small and should be extended before deployment-level capacity conclusions.

## Intended use

FlexEngine is an educational/research runtime and portfolio-quality systems artifact. Review security, licensing, model terms, and operational safeguards before adapting it for real users.
## 2026 warm serving upgrade

A second, warm benchmark campaign was completed on 2026-11-09 after adding an
adaptive scheduler, causal phase telemetry, optional FlashInfer paged decode,
fair fused-backend prefill, and prefix-cache effectiveness counters.

Methodology: 20 warm-up requests followed by 200 measured W4 requests per
configuration, Poisson arrivals, concurrency 8, 32 output tokens, and one
independent run per configuration. The matrix contains 25 configurations and
completed 5,000/5,000 measured requests with zero client failures. Because the
user selected one repetition, the aggregate values are point estimates; there
is no meaningful across-run confidence interval.

| Study | Key result |
|---|---|
| Attention | materialized 0.992, Triton 1.000, FlashInfer 0.998 req/s |
| Attention quality | Triton had the best Goodput: 0.620 req/s |
| CUDA Graph + Triton | SLO pass rate 64.5% -> 98.5%; TTFT P99 1682 -> 824 ms |
| Adaptive scheduler | SLO pass 91% at rate 0.5, 26% at 1.0, 0% at 1.5 |
| Token budget | 256 was best in this run: 27.5% SLO pass |
| Prefix cache, W5 75% | throughput unchanged; TPOT P99 207 -> 188 ms, SLO 48% -> 43% |

The earlier 62.7x result is a kernel microbenchmark against Python blockwise
attention, not an end-to-end engine speedup. In the fair warm end-to-end test,
all three attention backends were near 1 req/s; Triton improved service quality
rather than aggregate throughput. Diagnostic aborted runs are retained for
root-cause evidence but excluded from the formal aggregate.

Artifacts:

- `results/upgrade_20261109/aggregate.csv`
- per-configuration `run-1/summary.json`, client JSONL and engine traces; new server logs are under `logs/upgrade/`
- `docs/superpowers/specs/2026-11-09-serving-research-upgrade-design.md`
- `docs/superpowers/plans/2026-11-09-serving-research-upgrade.md`

Reproduce the upgraded matrix:

```bash
flexengine run-warm-benchmarks
flexengine analyze-warm-benchmarks \
  --input results/upgrade_20261109 --repetitions 1
```

The runner is resumable: an existing `run-N/summary.json` is skipped. To obtain
publishable uncertainty estimates, change `repetitions` to at least 5 in
`data/config/warm_benchmark_matrix.json` and run on an otherwise idle GPU.
