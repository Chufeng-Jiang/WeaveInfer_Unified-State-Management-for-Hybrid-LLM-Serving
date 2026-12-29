# FlexEngine experiment history

[中文](README.zh-CN.md) · [Detailed reports and data](archive/) · [Test results](../../TEST_RESULTS.txt)

**4.1 cleared the queueing bottleneck on the tested burst workload. 4.2 sped up decode, but the 4B default traded throughput for closer numerical agreement. 5.0 passed functional regression testing. The latest cross-engine measurements still describe 4.2.**

## Reading the results

- W1 and 2.0 used an RTX 3080 Ti Laptop GPU. The main experiments from 3.x through 5.0 used a single RTX 5090. Here, 4B and 9B refer to Qwen3.5. Lengths give input tokens / maximum output tokens. EOS may shorten the response.
- TTFT measures time to first token. P95 is the 95th percentile. SLO attainment is the share of requests meeting the target. Goodput counts those requests per second. For 4.0 and 4.1 the first visible text had to arrive within two seconds and subsequent visible gaps within 200 ms. An SSE event may contain multiple tokens.
- Compare baselines within each experiment. Milestones 3.0–3.2 were validated together. The 3.3.1 study reran both 3.2 and 3.3. W1 and 2.0+ label experiments.

## Early experiments · Single-model serving

### W1 · Qwen2.5 baseline

**Goal** Find out whether more concurrency lets more requests meet their deadlines.

**Changes** Replayed W1 on Qwen2.5-0.5B with materialized SDPA and blockwise attention on an RTX 3080 Ti Laptop GPU. Each configuration ran three times.

**Results** Raising SDPA concurrency from 1 to 8 increased throughput from 20.31 to 42.69 tok/s, but SLO passes fell from 72/72 to 0/72. At concurrency 4, blockwise attention delivered 3.89 tok/s versus 35.12 for SDPA. Later experiments tracked both throughput and SLO attainment. [Evidence](archive/BENCHMARK_REPORT_20261108.md)

### 2.0 · Reproducible serving experiments

**Goal** Separate the effects of scheduling, caching and graph replay.

**Changes** Added Qwen2.5-0.5B/1.5B, continuous batching, paged KV, prefix reuse, chunked prefill, Triton and CUDA Graphs. Replayed fixed traces and reconciled client and server records.

**Results** All 936 requests completed across 39 configurations, three runs and eight requests per run. W4 measured 0.892 req/s with FCFS and 0.965 with SLO-aware scheduling. In a separate materialized-attention test, graph replay raised throughput from 1.108 to 3.034 req/s, a 2.74× gain. [Evidence](archive/FINAL_REPORT.md)

**Early CPU validation** On 2026-11-08, 42 tests passed in 1.60 seconds on Linux 6.18.57 with Python 3.13.5 and PyTorch 2.10.0+cpu. Three optional real-model or Transformers tests were skipped. CUDA was unavailable.

### 2.0+ · Warm serving quality

**Goal** Check whether graph replay improves tail latency after warm-up.

**Changes** Added adaptive decode reservation, FlashInfer GQA and phase timing. Each of 25 configurations ran once with 20 warm-up and 200 measured requests.

**Results** All 5,000 requests completed. Enabling CUDA Graphs with Triton raised the SLO pass rate from 64.5% to 98.5% and cut P99 TTFT from 1,682 to 824 ms. Reusing prefixes at 75% sharing did not improve throughput. [Evidence](archive/FINAL_REPORT.md)

## 3.0–3.2 · Models and state

### 3.0 · Five Qwen models

**Goal** Serve full-attention and hybrid models through one interface.

**Changes** Pinned revisions for Qwen3-4B/8B and Qwen3.5-0.8B/4B/9B. Compared first-step logits with Transformers using identical weights.

**Results** All five matched the reference top token on the same prompt. The lowest cosine similarity was 0.999792. This check covered one decoding position. [Evidence](archive/FLEXENGINE_3_2_CN.md)

### 3.1 · Unified hybrid state

**Goal** Prevent state leakage during cancellation, preemption and slot reuse.

**Changes** Coordinated reservations and commits for KV pages, convolution and recurrent state. Added adaptive checkpoints, state-aware scheduling and memory-aware preemption.

**Results** Across 45 request steps per model on 4B and 9B, all checked logits and convolution and recurrent tensors matched DynamicCache element for element. Another 10,000 randomized CPU lifecycle checks ran. [Evidence](archive/FLEXENGINE_3_2_CN.md)

### 3.2 · Cross-architecture validation

**Goal** Test whether scheduling and recovery generalize across linear mixers.

**Changes** Added OLMo Hybrid 7B and Nemotron Nano 9B v2, architecture-aware costs and matched decode-first and state-aware replays on all seven models.

**Results** All 84 requests across 14 groups met the SLO. On all five hybrids, the first four greedy tokens matched their respective baselines after prefix restoration and forced preemption. Six requests per group provide little evidence for ranking policies. [Evidence](archive/FLEXENGINE_3_2_CN.md)

## 3.3–3.5 · Scheduling, execution and storage

### 3.3 · Scheduling effects by model

**Goal** Reduce first-token tail latency under decode pressure.

**Changes** Separated cold and steady-state costs, updated P50/P95 estimates online and switched policies while adapting chunks to deadlines.

**Results** At 2.5 req/s, automatic scheduling reduced 9B P95 TTFT from 980.6 to 825.7 ms versus 3.2 state-aware scheduling. On 4B it rose from 955.4 to 1,235.0 ms. At 4 req/s, 4B SLO passes fell from 61/72 to 49/72. [Evidence](archive/FLEXENGINE_3_3_CN.md)

### 3.3.1 · Reducing 4B queueing

**Goal** Let small models admit waiting prefills sooner when decode has slack.

**Changes** Tuned scheduling by weight size, protected deferred requests, adjusted sparse cost buckets and batched cached decode rows.

**Results** A fresh three-version comparison measured 4B P95 TTFT of 754.0, 1,112.3 and 450.6 ms for 3.2, 3.3 and 3.3.1 at normal load. Mean queueing fell from 199.5 ms in 3.3 to 15.8 ms. Under pressure, 4B throughput rose 46.7% versus 3.3. [Evidence](archive/FLEXENGINE_3_3_1_CN.md)

### 3.3.2 · Hardware calibration

**Goal** Reduce cost prediction errors across execution paths.

**Changes** Modeled attention, linear mixers, MLP, state traffic and overhead separately. Calibrated device copies and GEMM and checked profile compatibility.

**Results** Compared with 3.3.1 at eight slots, mean absolute error of the P95 estimate fell from 6.12 to 5.67 ms on 4B and from 6.96 to 4.96 ms on 9B. At four slots the 4B error rose from 3.48 to 5.96 ms. [Evidence](archive/FLEXENGINE_3_4_CN.md)

### 3.4 · Hybrid kernels and graph replay

**Goal** Reduce state transfers, kernel launches and unnecessary vocabulary projections.

**Changes** Implemented direct slot access in Triton, fused convolution, normalization and gate operations, selective LM Head and hybrid decode graphs for 1/2/4/8/16 rows.

**Results** At eight slots and up to 48 output tokens, 3.3.1, 3.4 eager and 3.4 graph delivered 111.88, 156.00 and 187.52 tok/s on 4B and 93.26, 137.12 and 141.53 on 9B. On short requests at four slots, 4B P95 TTFT rose from 292.7 to 312.1 ms. [Evidence](archive/FLEXENGINE_3_4_CN.md)

### 3.5 · Cold snapshot capacity and fidelity

**Goal** Reduce the cost of retaining hybrid prefixes and measure compression error.

**Changes** Indexed prefixes in a radix tree and evicted by reclaimable pages and recomputation cost. KV pages stayed on GPU while linear state moved asynchronously to pinned CPU memory with prefetching.

**Results** All eight tiered replays per model matched uncached output. FP32, BF16 and INT8 used 49.50, 25.50 and 13.875 MiB per CPU slot. Across 320 positions per model, FP32 matched every reference top token. INT8 agreement fell to 85.31% on 4B and 79.69% on 9B. FP32 remains the default. [Evidence](archive/FLEXENGINE_4_0_CN.md)

## 4.0–4.2 · Serving performance

### 4.0 · High-load serving baseline

**Goal** Test whether gains on short runs hold under repeated bursts.

**Changes** Standardized request traces, cross-engine metrics and resource checks. Ran three independent rounds of 1,000 requests per model at concurrency 16, 128/32, 50% shared prefix and 12 req/s.

**Results** Both models completed 3,000 requests, but only 660 on 4B and 318 on 9B met the SLO. Despite 98.4% prefix hit rates, P95 TTFT reached 6.67 and 14.48 seconds. Queueing became the next priority. [Evidence](archive/FLEXENGINE_4_0_CN.md)

### 4.1 · Reducing queueing in mixed batches

**Goal** Improve SLO attainment at high load and lower the cost of 9B mixed steps.

**Changes** Packed variable-length prefills with decode rows, shared projections and page tables, and corrected hot snapshot restore costs and scheduling budgets. Replayed the 4.0 workload.

**Results** Both models met the SLO on 3,000/3,000 requests in the final three runs. Mean 9B mixed-step time fell from 91.80 to 37.57 ms. Mean decode-only time rose 3.51% on 4B and 2.61% on 9B. Batch sizes also changed, motivating a fixed-shape test. [Evidence](archive/FLEXENGINE_4_1_CN.md)

**Matched end-to-end results** · [Final paired measurements](archive/RTX5090_4_1/guarded/paired.csv)

| Model | Version | SLO pass rate | Goodput (req/s) | Output tok/s | P95 TTFT (ms) |
|---|---|---:|---:|---:|---:|
| 4B | 4.0 | 22.00% | 2.504 | 364.19 | 6,673.66 |
| 4B | 4.1 | 100% | 12.000 | 384.00 | 141.93 |
| 9B | 4.0 | 10.60% | 1.094 | 330.16 | 14,478.89 |
| 9B | 4.1 | 100% | 12.000 | 383.82 | 179.67 |

At 12 req/s and at most 32 output tokens per request, the offered load capped throughput at 384 tok/s. The 4.1 run approached that ceiling, leaving peak capacity unknown.

### 4.2 · Decode speed and numerical agreement

**Goal** Isolate the decode regression and address top-token differences in 4B mixed batches.

**Changes** Consolidated graph inputs and reused RoPE factors. The 4B default preserves per-request projection shapes and recurrence order. Fast mode remains optional on 4B and is the 9B default.

**Results** At 16 fixed rows, decode forward time fell from 10.52 to 9.56 ms on 4B and 13.99 to 13.01 ms on 9B. Against the unpacked reference, 4B agreement improved from 614/620 to 620/620 with the default. Fast mode remained at 614/620. Default mixed steps took roughly twice as long as fast mode. [Evidence](archive/FLEXENGINE_4_2_CN.md)

**Single overload run** · [HTTP data](archive/RTX5090_4_2/throughput.csv) · [Numerical checks](archive/RTX5090_4_2/precision.csv)

Concurrency stayed at 16 with 128/32 tokens and 50% prefix sharing. The offered rate rose to 128 req/s. Each group had 1,000 requests. Throughput includes drain time.

| Model | Version and mode | Output tok/s | vs 4.1 | SLO passes |
|---|---|---:|---:|---:|
| 4B | 4.1 fast | 631.50 | — | 62 |
| 4B | 4.2 grouped (default) | 542.71 | −14.06% | 12 |
| 4B | 4.2 fast | 711.84 | +12.72% | 64 |
| 9B | 4.1 fast | 576.80 | — | 48 |
| 9B | 4.2 fast (default) | 613.49 | +6.36% | 48 |

Even the fastest 4B configuration met the SLO on only 64/1,000 requests. Top-token agreement measures fixed-position numerical differences and cannot establish free-generation quality.

### 4.2 · Seven-model comparison (phase 1)

**Goal** Measure the gap to vLLM and SGLang under matched inputs and concurrency.

**Changes** Compared FlexEngine 4.2.0, vLLM 0.36.0 and SGLang 1.0.1 on seven models. Paired lengths were 128/32, 512/128 and 2048/128 at concurrency 1, 4, 8 and 16. Each configuration ran once with 64 requests.

**Results** Of 252 configurations, 240 produced valid measurements and all 15,360 timed requests completed. SGLang lacked OLMo Hybrid support, excluding 12 configurations. FlexEngine trailed both engines in all 72 common configurations. Its geometric mean throughput ratios were 39.33% of vLLM and 39.86% of SGLang. [Evidence](archive/RTX5090_phase1/README.md)

**The relative gap widened with concurrency** · [Runs](archive/RTX5090_phase1/runs.csv) · [Audit](archive/RTX5090_phase1/audit.json) · [Dashboard](archive/RTX5090_phase1/dashboard.html)

| Concurrency | Common cases | FlexEngine / vLLM | FlexEngine / SGLang |
|---:|---:|---:|---:|
| 1 | 18 | 61.24% | 59.07% |
| 4 | 18 | 44.23% | 45.56% |
| 8 | 18 | 36.73% | 35.43% |
| 16 | 18 | 24.05% | 26.48% |

Each configuration has equal weight in the geometric mean of throughput ratios. At concurrency 16, the share of 9B GPU step time spent in mixed batches rose from 23.0% to 78.1% as input grew from 512 to 2,048 tokens. A single run cannot estimate run-to-run variation.

## 4.2.1–5.0 · Reliability and refactoring

### 4.2.1 · Serving failures

**Goal** Keep serving after a trace write fails and prevent clients from waiting on a dead worker.

**Changes** Isolated trace writes and exposed trace_error. A worker failure closes admission and notifies active and queued clients. Overload and unavailability have distinct responses.

**Results** Injected write failures still allowed completions. A failed worker led to HTTP 503 on readiness, health and new requests. A full queue returned 429. These fixes shipped in the same commit as 5.0. [Evidence](../../tests/integration/test_worker_health.py)

### 5.0 · Refactor and regression testing

**Goal** Separate responsibilities, remove duplicate execution paths and verify all seven models.

**Changes** Flattened the source layout, separated requests, scheduling, storage and execution, and centralized kernel eligibility. Added benchmark resume and auditing, prioritized waiting cancellations between steps and listed test files explicitly.

**Results** The 5090 passed 577/577 tests with zero skips in 182.83 seconds. Source and isolated wheel each passed 502 non-GPU tests. Each host passed 30 consecutive SSE disconnect checks with KV reclamation. A two-case 0.8B resume test verified all six measured requests and report generation. No 5.0 versus 4.2 performance comparison was run. [Evidence](archive/tests/flexengine-5.0.txt)

## Version and commit index

Dates refer to commits. Several milestones shipped together. Use the corresponding code and flags for reproduction, as archived commands may predate the 5.0 CLI.

| Version | Commit date | Scope | Git |
|---|---|---|---|
| 2.0 | 2026-11-09 | Warm serving report | [fde2ba7](https://github.com/Chufeng-Jiang/FlexEngine/commit/fde2ba7402febfd5caeb05724fc01d51c974749b) |
| 3.0–3.2 | 2026-12-27 | Models and state | [d3df7eb](https://github.com/Chufeng-Jiang/FlexEngine/commit/d3df7eb87dbfbb2f373e1069a62d54fc3f2d8c7a) |
| 3.3–3.3.1 | 2026-12-27 | Scheduling and regression fix | [58408e4](https://github.com/Chufeng-Jiang/FlexEngine/commit/58408e4031db75cbeab41f3615d37c911fd0324c) |
| 3.3.2–3.4 | 2026-12-27 | Calibration and kernels | [9a546c9](https://github.com/Chufeng-Jiang/FlexEngine/commit/9a546c9802ed92d4da35ee09f10d3f6df53ae92c) |
| 3.5–4.0 | 2026-12-27 | Cache and benchmarks | [115be43](https://github.com/Chufeng-Jiang/FlexEngine/commit/115be43a4c9c46ba9dfc170e41e8e793982077ed) |
| 4.1 | 2026-12-28 | Mixed batches | [5070862](https://github.com/Chufeng-Jiang/FlexEngine/commit/507086280f8f5c66e699439247098bbf03ea5e25) |
| 4.2 | 2026-12-28 | Decode and numerical changes | [2c30834](https://github.com/Chufeng-Jiang/FlexEngine/commit/2c30834ac623581c8d792aff624724f177bdd9bb) |
| 4.2 | 2026-12-28 | Throughput and numerical results | [8693f74](https://github.com/Chufeng-Jiang/FlexEngine/commit/8693f74af01b13b51972e9396ac09bd5c6afff2d) |
| 4.2 | 2026-12-28 | Cross-engine results | [842fdcf](https://github.com/Chufeng-Jiang/FlexEngine/commit/842fdcfb7a9af752dab293f5d97be7bdd350c7c3) |
| 4.2.1–5.0 | 2026-12-28 | Reliability and refactor | [c5f2969](https://github.com/Chufeng-Jiang/FlexEngine/commit/c5f29694f63c7fe308f073d2600c4d4404c0f0f1) |

## Historical artifacts

[Workload configurations](archive/config/) · [Environment snapshots](archive/environment/) · [Nsight captures](archive/profiling/) · [4.0 export tool](archive/tools/)

These artifacts describe earlier experiments. See the [runtime environment](../../data/environment/runtime/), [benchmark guide](../../benchmarks/configs/README.md) and [record manifest](../../experiment-records/manifest.csv) for current paths.

The test suites changed over time. See the [577-test pre-rename run](archive/tests/flexengine-5.0.txt), the [570-test post-cleanup run](archive/tests/weaveinfer-5.0-62c243a.txt) and [current validation scope](../../TEST_RESULTS.txt).
