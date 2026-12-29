# WeaveInfer: Unified State Management for Hybrid LLM Serving

**English** · [简体中文](README.zh-CN.md) · [State management](#hybrid-state-management) · [Scheduling](#architecture-aware-scheduling) · [Results](#experimental-results) · [Quick start](#quick-start) · [Run the server](#create-the-environment-and-run-weaveinfer)

WeaveInfer is a single-GPU LLM serving engine that manages **KV pages, convolution state and recurrent state** together across Transformers and hybrid decoders. Requests share prefix computations and update private state as they diverge. The scheduler uses restore costs and decode deadlines to decide how much prefill fits in the next batch.

**5.0** · **7 models across 4 families** · [Validation and known issues](TEST_RESULTS.txt) · [vLLM and SGLang comparison](#flexengine-vs-vllm-vs-sglang)

![Requests A and B share read-only KV pages but update private recurrent slots. The scheduler estimates whether a prefill chunk for C fits alongside both decodes.](docs/figures/hybrid-serving.svg)

*Example step. A and B have branched from a common prompt. C is waiting for prefill. The scheduler can include part of C in the next batch if the estimated step time and available pages allow it.*

## Hybrid State Management

Attention reads earlier tokens from KV pages. Gated DeltaNet and Mamba-2 also update a running state in place. Reusing a hybrid prefix requires both representations at **the same token boundary**.

1. **Find a reusable prefix.** The [radix index](src/memory/radix.py) matches exact tokens at page boundaries. The [checkpoint manager](src/memory/checkpoints.py) compares restore time with the cost of recomputing the prefix and accounts for shared pages when choosing what to evict.
2. **Isolate each continuation.** A and B share read-only KV pages 2, 5 and 8. Each gets its own writable tail and a copy of the convolution and recurrent state in a [private slot](src/memory/state_pool.py). Updating slot 7 cannot change slot 11.
3. **Move cold snapshots off GPU.** The [cold cache](src/memory/cold.py) asynchronously transfers linear state to pinned CPU memory and prefetches likely restores. KV pages stay on the GPU. The [state manager](src/memory/hybrid.py) commits a reservation after a successful forward and invalidates affected state after a failed in-place update.

**What we measured.** In the [3.5 tiered-cache replay](experiment-records/results/validation40/exported-final/tiers.csv), Qwen3.5-4B and 9B each reused 256 tokens and took 68 steps instead of 72. All eight outputs per model matched uncached execution, including three cold restores. The test did not isolate the speedup from prefetching alone.

## Architecture-Aware Scheduling

A new prompt competes with active decoders for GPU time and cache space. The [scheduler](src/scheduler/state_aware.py) uses the model's architecture and the cost of the **whole proposed batch** to decide how much prefill to admit.

| Decision | Inputs | Action |
|---|---|---|
| Which request runs next? | First-token deadlines, queue age, reusable tokens and restore cost | Prioritize urgent work and give deferred prompts a chance to progress. |
| How much of C fits? | Decode time remaining, predicted P95 step latency, token budget and free pages | Try a smaller chunk or defer C if it would delay A and B. |
| What happens under memory pressure? | Reclaimable pages, shared ownership and estimated replay time | Evict idle prefixes first, then select a preemption victim if necessary. |

The [cost model](src/scheduler/cost_model/) estimates attention, linear mixers, MLP, state traffic and fixed overhead. It separates cold-start samples from steady-state observations and updates predictions with measured step times. With `--policy auto`, the [controller](src/scheduler/controller.py) uses a sliding window and minimum dwell time to limit policy oscillation.

**Why model size matters.** At 2.5 requests/s, automatic scheduling in 3.3 reduced P95 time to first token on Qwen3.5-9B by 15.8% but increased it on 4B by 29.3% versus 3.2. In a [fresh three-version comparison](docs/experiments/archive/FLEXENGINE_3_3_1_CN.md), 3.3.1 introduced size-specific scheduling and batched decode. The 4B P95 fell from 1,112.3 ms in 3.3 to 450.6 ms. [Original 3.3 study](docs/experiments/archive/RTX5090_3_3.csv)

### Executing the batch

[One worker](src/engine/worker.py) runs continuous batches for one model per process. [Triton kernels](src/kernels/) update state by slot ID. [Packed Qwen3.5 batches](src/kernels/deltanet/packed_qwen.py) share work across prefill and decode, and the [LM head](src/models/projection.py) skips rows that need no sample. Eligible decode batches replay [CUDA Graphs](src/execution/graphs/) for 1, 2, 4, 8 or 16 rows.

The [runtime](src/engine/runtime.py) commits state before streaming tokens over the OpenAI-compatible completions API. It supports cancellation and one bounded replay for eligible out-of-memory failures before publication. [Engine architecture](docs/ARCHITECTURE.md)

## Validated models

| Model IDs | Decoder | Reusable state |
|---|---|---|
| `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | Full attention | KV pages |
| `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` | Gated DeltaNet + gated attention | KV + snapshot |
| `allenai/Olmo-Hybrid-7B` | DeltaNet + full attention | KV + snapshot |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | Mamba-2 + GQA + MLP | KV + snapshot |

The [adapter registry](src/models/registry.py) selects a decoder without executing remote model code. [Pinned revisions](src/models/revisions.py) also include Qwen2.5 checkpoints for parity tests.

## Experimental results

The [last full RTX 5090 run](docs/experiments/archive/tests/weaveinfer-5.0-62c243a.txt) passed 570 tests across seven models. The current build passed 500 CPU tests. One Qwen3.5-4B mixed decode accuracy check failed on the RTX 3080 Ti Laptop GPU and reproduced on the preceding commit. See [current results](TEST_RESULTS.txt). The performance studies below used earlier releases on the same GPU model. A matched 5.0 throughput comparison is still outstanding.

### FlexEngine vs. vLLM vs. SGLang

These measurements predate the WeaveInfer rename. Tables, charts and archived runs retain the original **FlexEngine** name.

**One RTX 5090, BF16, 16 concurrent clients.** Each prompt contained 512 tokens with a 50% shared prefix and a limit of 128 output tokens. Each engine had exclusive use of the GPU and ran the same model revision and request trace. The table shows actual output throughput in tok/s. Higher is better.

| Model | FlexEngine 4.2.0 | vLLM 0.36.0 | SGLang 1.0.1 |
|---|---:|---:|---:|
| Qwen3.5-0.8B | **1,513.0** | 3,265.6 | 3,533.3 |
| Qwen3.5-4B | **530.7** | 1,350.5 | 1,540.7 |
| Qwen3.5-9B | **610.8** | 944.4 | 936.4 |
| Qwen3-4B | **126.6** | 1,718.7 | 2,012.6 |
| Qwen3-8B | **108.6** | 1,141.9 | 1,223.9 |
| OLMo Hybrid 7B | **367.2** | 786.5 | — |
| Nemotron Nano 9B v2 | **336.4** | 768.4 | 367.1 |

On Qwen3.5-9B, all three engines generated 128 tokens for every request. FlexEngine reached **610.8 tok/s**, about 65% of either baseline. The gap was wider on Qwen3-8B, where FlexEngine delivered 108.6 tok/s and both baselines exceeded 1,100 tok/s.

Some models stopped early, so actual output lengths varied. The dash marks OLMo Hybrid support missing from the tested SGLang environment. Those cases are excluded from the three-way comparison.

#### The throughput gap widened with concurrency

The full study paired 128/32, 512/128 and 2,048/128 input and maximum output lengths at concurrency 1, 4, 8 and 16. Each configuration ran once with 64 timed requests. Of 252 configurations, 240 completed a total of 15,360 requests and 12 were unsupported.

FlexEngine trailed both baselines in **all 72 matched configurations**. The geometric mean of per-configuration throughput ratios was **39.33% of vLLM** and **39.86% of SGLang**, with equal weight for each configuration.

![FlexEngine throughput relative to vLLM and SGLang fell from 61.24% and 59.07% at concurrency 1 to 24.05% and 26.48% at concurrency 16](docs/experiments/throughput-v4.2.svg)

C denotes client concurrency. Each level covers six models and three length pairs. A ratio of 100% means equal throughput with that baseline. A single run cannot establish run-to-run variation.

[Experiment history](docs/experiments/README.md) · [Raw measurements](docs/experiments/archive/RTX5090_phase1/runs.csv) · [Offline dashboard](docs/experiments/archive/RTX5090_phase1/dashboard.html) · [Audit](docs/experiments/archive/RTX5090_phase1/audit.json)

### 4.1 · Mixed batches cut time to first token

At 16 concurrent requests, each Qwen3.5 model served three independent runs of 1,000 requests per version. Bursts arrived at 12 req/s with 128 input tokens, up to 32 output tokens and a 50% shared prefix.

| Model | P95 TTFT (ms) | SLO pass rate | Goodput (req/s) | Output (tok/s) |
|---|---:|---:|---:|---:|
| 4B | 6,673.66 → **141.93** | 22.0% → **100%** | 2.504 → 12.000 | 364.19 → 384.00 |
| 9B | 14,478.89 → **179.67** | 10.6% → **100%** | 1.094 → 12.000 | 330.16 → 383.82 |

Each cell reads **4.0 → 4.1**. A request passed if visible text began within 2 s and subsequent visible gaps stayed within 200 ms. On 9B, mean mixed-step time fell from 91.80 to 37.57 ms. The offered load capped throughput at 384 tok/s, so this test measures responsiveness under load. [Paired data](docs/experiments/archive/RTX5090_4_1/guarded/paired.csv)

### 4.2 · Decode speed and numerical agreement

At a fixed 16 rows, decode forward time fell from 10.52 to 9.56 ms on 4B and from 13.99 to 13.01 ms on 9B. End-to-end results also depend on how prefill rows are grouped. The separate overload test below raised the rate to **128 req/s** for one run of 1,000 requests per configuration, keeping concurrency, lengths and prefix sharing unchanged.

| Model | 4.2 packed mode | 4.1 → 4.2 HTTP tok/s | Change | 4.2 top-1 matches |
|---|---|---:|---:|---:|
| 4B | grouped (default) | 631.50 → 542.71 | −14.06% | 620/620 |
| 4B | fast | 631.50 → 711.84 | +12.72% | 614/620 |
| 9B | fast (default) | 576.80 → 613.49 | +6.36% | 620/620 |

The 4B default preserves per-request projection shapes and recurrence order. It matched every tested position against the unpacked reference, at a cost in mixed-step time. This separate numerical check measures agreement on fixed inputs. Even the fastest 4B run met the SLO on only 64 of 1,000 requests under overload.

[Decode](docs/experiments/archive/RTX5090_4_2/decode.csv) · [HTTP](docs/experiments/archive/RTX5090_4_2/throughput.csv) · [Numerical checks](docs/experiments/archive/RTX5090_4_2/precision.csv)

## Quick start

Upgrading from FlexEngine? Run `python -m pip uninstall flexengine-runtime` in the project environment before installing WeaveInfer. Use `weaveinfer` for Python imports, CLI commands and benchmark engine IDs. Update environment variables to `WEAVEINFER_*` and Prometheus queries to `weaveinfer_*`. Start a new benchmark manifest for the renamed code.

Use Linux or WSL2, Python 3.10+ and a CUDA build of PyTorch compatible with your GPU. Run from the repository root. The first launch requires access to the pinned weights or a populated Hugging Face cache.

```bash
python -m pip install -e '.[dev,triton]'
weaveinfer check-env
weaveinfer serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 4 --hybrid-state-slots 4 \
  --prefill-chunk-size 256 --token-budget 512 --trace-dir results/first-trace
```

From a second terminal, check readiness and stream a completion.

```bash
curl -fsS http://127.0.0.1:8080/readyz
curl -N http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

Use `GET /healthz` for scheduler and cache counters, `GET /metrics` for Prometheus and `DELETE /v1/requests/{request_id}` for cancellation. HTTP 429 signals a full queue and 503 an unavailable worker. A `trace_error` indicates incomplete telemetry. Keep the service on a trusted network. It provides text completions without authentication.

### Accelerated Qwen3.5 serving

<details>
<summary>Run Qwen3.5-9B with packed prefill, CUDA Graphs and tiered checkpoints</summary>

Stop the previous server before reusing port 8080. Size the pools for the available GPU memory.

```bash
weaveinfer serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-9B \
  --policy auto --attention triton --cost-microbench --cuda-graph --hybrid-kernels \
  --packed-prefill --prefix-cache --checkpoint-policy adaptive --checkpoint-slots 4 \
  --checkpoint-interval 64 --cold-slots 4 --max-num-seqs 16 --hybrid-state-slots 16 \
  --max-model-len 2048 --num-blocks 2048 --prefill-chunk-size 256 --token-budget 512
```

- With `--packed-prefill`, `--packed-numerics auto` selects grouped execution on 4B and fast execution on 9B. The [eligibility checks](src/execution/capabilities.py) enforce position, token and row-order limits.
- Use `--cost-microbench` for hardware calibration or `--cost-profile DIR` to load compatible traces. Write new traces to a separate directory.
- FP32 is the default for cold recurrent state. BF16 and INT8 reduce host storage but can change greedy outputs. [Compression measurements](experiment-records/results/validation40/exported-final/compression.csv)

</details>

See [EngineConfig](src/core/config.py) and `weaveinfer serve --help` for defaults, policy selection and attention backends. Install the `flashinfer` extra for FlashInfer.

## Benchmarks and tests

Preview the [252-case matrix](benchmarks/configs/phase1.json) without loading weights or launching servers. The plan uses the installed WeaveInfer version. See the [benchmark guide](benchmarks/configs/README.md) for collection, resume, validation and reporting.

```bash
weaveinfer benchmark run --config benchmarks/configs/phase1.json --dry-run
```

<details>
<summary>Replay HTTP traffic or run an independent three-round smoke test</summary>

Replay against the running 4B server.

```bash
weaveinfer benchmark replay --url http://127.0.0.1:8080/v1/completions \
  --model Qwen/Qwen3.5-4B --requests 20 --concurrency 2 --workload w1 \
  --max-output-tokens 32 --output results/client
```

For the managed suite, stop the existing service and use a fresh output directory on an idle GPU.

```bash
weaveinfer production plan --engine weaveinfer --model Qwen/Qwen3.5-4B \
  --concurrency 4 --input-length 128 --output-length 32 --prefix-share 50 \
  --arrival burst --pressure low --requests 16 --repeats 3 --smoke --output results/example.jsonl
weaveinfer suite results/example.jsonl --smoke --output results/example --rate 8
weaveinfer production analyze results/example --output results/example-report
```

Use `weaveinfer benchmark capacity` and `decode` to measure sustained throughput and decode latency. The [benchmark guide](benchmarks/configs/README.md) explains how to compare saved runs with `compare-capacity` and `compare-serving`.

Use `weaveinfer compare-versions --help` to compare CUDA Graph on and off in the current checkout and `weaveinfer soak --help` for lifecycle stress tests. [Profiling guide](docs/PROFILING.md)

</details>

### Verify the installation

```bash
ruff check src scripts tests
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -m pytest -q -m 'not gpu'
# Full suite on one CUDA GPU with the test weights and FlashInfer installed
bash scripts/test_all.sh -q
```

The [full suite](scripts/test_all.sh) needs the seven model checkpoints, Qwen2.5 test weights and FlashInfer. The [manual CPU workflow](.github/workflows/ci.yml) also checks the installed wheel outside the checkout.

[Documentation](docs/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Quick start](docs/QUICK_START.md) · [English experiments](docs/experiments/README.md) · [中文实验记录](docs/experiments/README.zh-CN.md) · [Test results](TEST_RESULTS.txt)

## Create the environment and run WeaveInfer

For local installation, follow the steps below. To use a container, see [Docker setup](docs/QUICK_START.md#docker). Run `weaveinfer export-env` to [export the serving environment](docs/QUICK_START.md#export-the-runtime-environment) without installing vLLM or SGLang.

Start a local **Qwen3.5-4B text completion server** with Linux x86_64 or WSL2, Git, curl, uv and an NVIDIA driver compatible with CUDA 13.2. This configuration was tested on a 16 GiB RTX 3080 Ti Laptop GPU. The first launch downloads the pinned model from Hugging Face unless it is already cached.

[Runtime requirements](data/environment/runtime/requirements.txt) · [Tested environment](data/environment/runtime/system.json) · [Experiment archive](experiment-records/README.md)

### 1. Set up the environment

Skip the first two lines if you are already in the repository root. If needed, install uv with `python3 -m pip install --user uv` and ensure `~/.local/bin` is on your `PATH`.

```bash
git clone https://github.com/Chufeng-Jiang/WeaveInfer_Unified-State-Management-for-Hybrid-LLM-Serving.git weaveinfer
cd weaveinfer
nvidia-smi
uv venv --python 3.13.5 .venv
source .venv/bin/activate
uv pip install -r data/environment/runtime/requirements.txt -e '.[triton]'
uv pip check
weaveinfer check-env
```

### 2. Start the server in terminal 1

Confirm that `weaveinfer check-env` shows your GPU name in the `gpu` field. This configuration allows two concurrent requests with up to 2,048 tokens each, including input and output. Leave the terminal open.

```bash
weaveinfer serve --host 127.0.0.1 --port 18080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 2 --hybrid-state-slots 2 \
  --num-blocks 256 --max-model-len 2048 --prefill-chunk-size 256 --token-budget 512
```

The server listens on localhost without authentication. It uses Triton attention. Without the optional `causal-conv1d` and `flash-linear-attention` packages, some hybrid operations fall back to slower PyTorch implementations.

### 3. Send a request from terminal 2

Wait for model loading to finish. The first command should return `"ready":true`. The second streams the completion.

```bash
curl -fsS http://127.0.0.1:18080/readyz
curl -fsSN http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-4B","prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

The stream ends with `data: [DONE]`. Press **Ctrl+C** in terminal 1 to stop the server and release GPU memory. For later launches, run `source .venv/bin/activate` from the project root and repeat step 2.
