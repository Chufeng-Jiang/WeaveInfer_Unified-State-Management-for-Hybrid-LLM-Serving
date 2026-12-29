# WeaveInfer 5.0 — Engine architecture

**English** · [简体中文](ARCHITECTURE.zh-CN.md) · [Documentation](README.md)

One service process hosts one model. A single worker runs inference on the GPU. The engine lock serializes admission, scheduling, cancellation, state commits and completion. HTTP connections consume events from per-request queues.

```mermaid
flowchart TD
    API[FastAPI / SSE] --> R[RequestManager]
    W[InferenceWorker] --> E[Engine.step]
    R --> E
    E --> S[Scheduler + cost model]
    S --> P[BatchPlanner]
    P --> M[KV pages + hybrid slots]
    P --> X[ModelExecutor]
    X --> A[Qwen / OLMo / Nemotron]
    A --> K[Attention / DeltaNet / Mamba kernels]
    X --> C[Commit leases]
    C --> O[OutputProcessor]
    O --> API
```

## Module map

The [package configuration](../pyproject.toml) maps the Python package `weaveinfer` directly to `src/`. The installed distribution is `weaveinfer-runtime`. The [source entry point](../src/weaveinfer.py) uses the same command dispatcher.

| Directory | Responsibility |
| --- | --- |
| [core](../src/core/) | Configuration, request states, batch features and exceptions |
| [engine](../src/engine/) | Worker lifecycle, locking, admission, step coordination and output |
| [scheduler](../src/scheduler/) | Policy selection, cost estimates, dynamic chunks, preemption and reservations |
| [memory](../src/memory/) | KV pages, reference counts, prefix indexes, state slots and tiered snapshots |
| [execution](../src/execution/) | Capability checks, batch execution, CUDA Graphs, sampling and counters |
| [models](../src/models/) | Pinned revisions, adapters, forward passes, projections and state mapping |
| [kernels](../src/kernels/) | Attention, DeltaNet, Mamba, normalization and state copies |
| [serving](../src/serving/) | HTTP API and CLI |
| [observability](../src/observability/) | Request and step traces, environment information, metrics and NVTX |
| [benchmarks](../src/benchmarks/) | Plan validation, collection, resume, audits and reports |
| [research](../src/research/) | Workloads, server launch, repeated runs, execution modes and analysis |
| [operations](../src/operations/) | Working directories and environment export |

## Request lifecycle

1. [RequestManager](../src/engine/request_manager.py) tokenizes the prompt, checks capacity and assigns an ID and a private random generator. A full queue rejects new arrivals. Cancellation during a forward pass waits for the step lock. The worker lets pending cancellations finish before starting another step.
2. [Engine](../src/engine/runtime.py) admits the request and looks for a reusable prefix. Attention layers share immutable KV pages. Hybrid layers also need a matching convolution and recurrent snapshot. Each active request gets a private writable slot. CPU offload moves linear state while KV pages remain on the GPU.
3. The scheduler weighs token budget, free pages, decode deadlines and recomputation cost. [BatchPlanner](../src/scheduler/reservation.py) reserves resources. Truncation or preemption can change the final row order and lengths.
4. [ModelExecutor](../src/execution/executor.py) tries graph replay for eligible decode-only batches. Otherwise it calls `forward(chunks, cache, batch)`. Results follow the reserved row order. Measured time updates the cost model and the engine commits state.
5. [OutputProcessor](../src/engine/output_processor.py) handles replay, sampling, text deltas and terminal events. Intermediate prefill chunks and replayed prefixes skip redundant sampling. Terminal requests release resources and send completion or error events.

## Execution and state ownership

[ExecutionCapabilities](../src/execution/capabilities.py) resolves features from the model, device, backend and configuration. The scheduler, cost model and adapters share that decision.

- The scheduler reserves a packed execution margin only when the configured maximum context fits. The executor checks the actual batch, so short batches can still qualify on a service with a longer context limit.
- Packed Qwen3.5 batches require at least one multi-token row, at most 4,096 new tokens in total and a maximum row end position of 2,048. Grouped mode requires initialized single-token rows to precede multi-token rows. Decode-only graph eligibility is checked separately.
- [ExecutionState](../src/execution/state.py) owns per-engine features, graph resources and execution counters. The immutable `BatchExecution.sampling_rows` controls vocabulary projection. `None` selects all rows, an empty tuple skips projection and other tuples select specific rows. The KV cache handles storage and addressing.
- Qwen2, Qwen3 and Qwen3.5 share `QwenAdapter`. OLMo and Nemotron use separate decoders with the same slot and output conventions.

## Failure handling

| Event | Response |
| --- | --- |
| Full queue | HTTP 429 for new requests. Existing requests continue. |
| Trace write failure | Record the first `trace_error`, disable further writes and continue serving. |
| Recoverable hybrid OOM before publication | Roll back reservations in reverse order, discard potentially modified state and retry each affected request at most once. |
| Fatal execution error, failure after publication starts or unexpected worker exit | Stop admission, notify active and waiting clients and release state. Health and readiness return HTTP 503. |
| Shutdown | Stop the worker, cancel remaining requests and release resources. |

[Worker health tests](../tests/integration/test_worker_health.py) cover trace failures, worker exit and unavailable endpoints. [Execution state tests](../tests/unit/test_execution_state.py) cover capability selection, batch isolation and fallback.
