# WeaveInfer 5.0 — API and limits

**English** · [简体中文](LIMITATIONS.zh-CN.md) · [Documentation](README.md)

## Deployment

One server process loads one model and runs one GPU worker. The built-in HTTP server has no authentication or TLS. Keep it on localhost or put an authenticated proxy in front of it. The [quick start](QUICK_START.md) uses a single local client.

## Request contract

[POST /v1/completions](../src/serving/api/server.py) accepts one string `prompt` and returns one choice. Set `stream` to `true` for SSE. Chat messages, images, prompt arrays and extra fields are unsupported.

| Optional field | Accepted value |
| --- | --- |
| `model` | Loaded model ID |
| `max_tokens` | Positive integer within the configured output and context limits |
| `temperature`, `top_k` | Temperature from 0 to 5 and a nonnegative integer for top-k |
| `priority`, `seed` | Integer from −10 to 10 and a nonnegative integer seed |

Use `DELETE /v1/requests/{request_id}` to cancel an active request. Unknown or finished IDs return 404. A full waiting queue returns 429 with `Retry-After: 1`. If the worker fails, check `GET /healthz` and the server log before restarting. Readiness returns 503 while unavailable.

## Memory and execution

- The [KV cache](../src/memory/allocator.py) and [hybrid state pool](../src/memory/hybrid.py) have separate budgets. Check both free KV blocks and state slots if admission stalls. CPU offload moves cold linear snapshots only. KV pages stay on the GPU.
- [Packed prefill](../src/execution/capabilities.py) requires compatible Qwen3.5 layers, CUDA, Triton attention, batched decode and hybrid kernels with pooled state. The engine checks each batch separately. [Execution limits](ARCHITECTURE.md#execution-and-state-ownership) describe row order and token limits.
- CUDA Graph replay applies to eligible decode batches. Enabling a feature alone does not demonstrate that a given batch used it. Inspect [step traces](PROFILING.md) to confirm execution.
- Model support follows the [adapter registry](../src/models/registry.py) and [pinned revisions](../src/models/revisions.py). Verify new checkpoints before using them for comparisons.

## Known numerical discrepancy

In the Qwen3.5-4B mixed decode test on an RTX 3080 Ti Laptop GPU, one slot output had a cosine similarity of 0.964159 to the native path, below the serial control at 0.978629. Both commit `62c243a` and this update reproduced the discrepancy. See [test results](../TEST_RESULTS.txt).
