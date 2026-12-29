# WeaveInfer 5.0 — Profiling

**English** · [简体中文](PROFILING.zh-CN.md) · [Documentation](README.md)

Activate the [runtime environment](QUICK_START.md) in the repository root. Stop any server sharing the GPU. The examples run in process without an HTTP client.

## Inspect one batch

The [engine driver](../src/research/profiling/engine.py) submits two prompts and runs up to eight steps. Use a fresh directory each time. The [trace writer](../src/observability/traces.py) appends JSONL rows but replaces metadata.

```bash
mkdir -p results
run_dir=$(mktemp -d results/profile.XXXXXX)
python -m weaveinfer.research.profiling.engine \
  --model Qwen/Qwen3.5-4B --attention triton --batch-size 2 --steps 8 \
  --trace-dir "$run_dir/trace"
head -n 1 "$run_dir/trace/steps.jsonl"
```

| File | What to inspect |
| --- | --- |
| `run_metadata.json` | Device, model, revision and engine configuration |
| `steps.jsonl` | Match `request_ids` to steps. Separate prefill and decode using `prefill_tokens` and `decode_tokens`. Compare `scheduler_ms`, `wall_ms` and `gpu_ms` when available. Check `cuda_graph_delta` for graph activity. |
| `requests.jsonl` | Terminal request states. Stopping at the step limit can cancel unfinished requests. |

For a running service, add `--trace-dir` with a new directory to the launch command. Check `/healthz` for `trace_error` before interpreting the files. See the [step schema](../src/observability/step.py).

## Measure paged attention

```bash
python -m weaveinfer.research.profiling.kernel \
  --backend triton --seq-len 512 --iters 10
```

The [kernel driver](../src/research/profiling/kernel.py) warms up before reporting `ms_per_call`. Keep the shape fixed to compare `triton`, `blockwise` and `materialized`. This timing excludes tokenization, scheduling and network delivery.

## Optional Nsight captures

Run after creating `results/` above. Add Nsight Systems and Nsight Compute to `PATH`. GPU counter access may require additional permissions.

```bash
run_dir=$(mktemp -d results/nsight.XXXXXX)
nsys profile --trace=cuda,nvtx,osrt --sample=none -o "$run_dir/engine" \
  python -m weaveinfer.research.profiling.engine \
  --model Qwen/Qwen3.5-4B --attention triton --batch-size 2 --steps 8 \
  --trace-dir "$run_dir/trace"

ncu --set basic --nvtx --nvtx-include attention_profile/ --launch-count 1 \
  -o "$run_dir/attention" python -m weaveinfer.research.profiling.kernel \
  --backend triton --seq-len 512 --iters 1
```

Open `engine.nsys-rep` to inspect gaps between launches and `attention.ncu-rep` to inspect the selected kernel. Measure client latency separately with profiling disabled.
