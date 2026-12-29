# WeaveInfer 5.0 — 性能分析

[English](PROFILING.md) · **简体中文** · [文档目录](README.zh-CN.md)

在仓库根目录激活[运行环境](QUICK_START.zh-CN.md)，先停止占用同一张 GPU 的服务。以下示例直接在进程内执行，无需 HTTP 客户端。

## 查看批次执行过程

[引擎分析脚本](../src/research/profiling/engine.py)提交两个提示词，最多运行八步。每次使用新目录。[追踪模块](../src/observability/traces.py)会向 JSONL 文件追加记录，同时覆盖元数据。

```bash
mkdir -p results
run_dir=$(mktemp -d results/profile.XXXXXX)
python -m weaveinfer.research.profiling.engine \
  --model Qwen/Qwen3.5-4B --attention triton --batch-size 2 --steps 8 \
  --trace-dir "$run_dir/trace"
head -n 1 "$run_dir/trace/steps.jsonl"
```

| 文件 | 查看内容 |
| --- | --- |
| `run_metadata.json` | 设备、模型、权重版本和引擎配置 |
| `steps.jsonl` | 用 `request_ids` 关联请求，通过 `prefill_tokens` 和 `decode_tokens` 区分预填充和解码。比较 `scheduler_ms`、`wall_ms` 以及可用时的 `gpu_ms`。通过 `cuda_graph_delta` 查看图执行情况。 |
| `requests.jsonl` | 请求终态。达到步数上限后，尚未完成的请求可能被取消。 |

如需追踪在线服务，在启动命令中增加 `--trace-dir` 并指定新目录。分析前检查 `/healthz` 中的 `trace_error`。字段定义见[单步记录](../src/observability/step.py)。

## 测量分页注意力

```bash
python -m weaveinfer.research.profiling.kernel \
  --backend triton --seq-len 512 --iters 10
```

[算子分析脚本](../src/research/profiling/kernel.py)先预热，再输出每次调用的平均耗时 `ms_per_call`。对比 `triton`、`blockwise` 和 `materialized` 时保持输入形状一致。该时间不含分词、调度和网络传输。

## 可选的 Nsight 采集

先按上文创建 `results/`，再把 Nsight Systems 和 Nsight Compute 加入 `PATH`。读取 GPU 性能计数器可能需要额外权限。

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

用 `engine.nsys-rep` 查看算子启动间隔，用 `attention.ncu-rep` 分析选中的内核。测量客户端延迟时，请另行关闭性能分析工具。
