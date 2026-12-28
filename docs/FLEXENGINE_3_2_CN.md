# FlexEngine 3.0–3.2 单卡验证报告

本次交付按三个里程碑合入同一套 3.2.0 运行时。每次启动一个模型，七款模型共用调度器、HTTP 服务和验证工具。模型权重由远端 Hugging Face 缓存提供。[原始方案](FLEXENGINE_HYBRID_SERVING_PLAN_CN.md) 中的长时间稳定性实验与外部框架性能对照仍是后续实验。

**验收记录**　本地非 GPU 测试通过 210 项。远端启用真实权重后默认收集并通过 235 项，出现 2 条 SWIG 弃用警告。对比用例清单发现默认收集遗漏了 `tests/gpu/test_triton_paged_attention.py`，按路径单独执行后 5 项全部通过，共覆盖 240 个不同用例。Ruff 与 `git diff --check` 通过。

## 1　模型与正确性

测试使用 NVIDIA GeForce RTX 5090，驱动 595.99.02，Python 3.12.16，PyTorch 2.14.1+cu130 和 Transformers 5.19.0。BF16 文本推理使用 Triton 分页注意力和 torch RMSNorm。远端没有安装 causal-conv1d、flash-linear-attention 或 mamba_ssm，线性层走 Transformers 的 PyTorch 实现。每个模型都使用[固定 revision](../src/flexengine/inference/models/revisions.py)，由[模型注册表](../src/flexengine/inference/models/registry.py)根据实际配置选择适配器。

| 里程碑 | 模型 | 首步 logits 余弦相似度 | 每 token KV | 单个线性状态槽 |
|---|---|---:|---:|---:|
| 3.0 | Qwen3-4B | 0.999792 | 144 KiB | — |
| 3.0 | Qwen3-8B | 0.999976 | 144 KiB | — |
| 3.0 | Qwen3.5-0.8B | 0.999988 | 12 KiB | 18.84 MiB |
| 3.0 | Qwen3.5-4B | 0.999963 | 32 KiB | 49.50 MiB |
| 3.0 | Qwen3.5-9B | 0.999978 | 32 KiB | 49.50 MiB |
| 3.2 | OLMo Hybrid 7B | 0.999995 | 120 KiB | 52.73 MiB |
| 3.2 | Nemotron Nano 9B v2 | 1.000000 | 16 KiB | 137.53 MiB |

以上余弦相似度来自提示词 `The capital of France is` 的最后位置，参考值由同一权重的 Transformers 全量前向计算。七款模型均与参考 top-1 一致，五款 Qwen 的 HTTP 续写均以 Paris 开头。这组检查覆盖执行路径，不能衡量综合生成质量。

- **3.0 多模型基础设施**　两款 Qwen3 验证了分页 KV 和 CUDA Graph 解码。三款 Qwen3.5 覆盖预填充分块、交错请求、跨页、取消和回收。0.8B 用于快速回归，4B 与 9B 用于实际状态容量对照。
- **3.1 状态一致性**　Qwen3.5-4B 和 9B 在同一模型上分别对照 DynamicCache 与状态池。每款模型按批量 1、2、4、8 做 3 个执行步，共 45 个请求步。所有被检查的 logits、卷积状态和递归状态逐元素完全相同。另有 10,000 次 CPU 随机请求生命周期检查，覆盖取消、释放、抢占、写入失败及旧句柄误用。
- **3.2 跨架构验证**　五款混合模型各恢复 16 token 的共享前缀，再生成分叉后缀，4 个贪心输出 token 与冷跑相同。将两个 32 token 请求的 KV 容量从 6 页降到 4 页，每款模型均在解码时触发 1 次抢占，重放后两条请求的 4 个输出 token 各自与无抢占基线一致。该压力用例关闭前缀复用，单独验证从头重放。

## 2　运行机制

| 能力 | 实现与限制 |
|---|---|
| [统一状态管理](../src/flexengine/engine/kv_cache/hybrid.py) | 每次执行预留 KV 页和活动槽，成功后提交位置。写前失败撤销新分配，写后失败使整个受影响状态失效。采样前发生可恢复 OOM 时最多重试一次。其它执行错误让实例退出就绪。 |
| [物理状态池](../src/flexengine/engine/kv_cache/state_pool.py) | 固定槽位按层布局，卷积使用模型精度，递归张量为 FP32。句柄检查归属和代际，CUDA 事件完成后才复用。KV 与线性池独立计量。显存预算只覆盖两池，权重、图池和临时工作区另计。 |
| [自适应快照](../src/flexengine/engine/kv_cache/checkpoints.py) | 固定模式按页对齐间隔切块并按 LRU 淘汰。自适应模式只考察自然对齐边界，按 60 秒半衰期估计复用，计算每个新增字节的预期重算收益，扣除存取成本，保护解码截止时间。已命中的页只读，递归状态复制到私有槽。只复用严格短于完整提示的精确前缀。 |
| [状态感知调度](../src/flexengine/engine/scheduler/state_aware.py) | 按首字和下一 token 的剩余时间、可恢复长度、优先级和重算成本决定准入与分块。每个批次扣除已规划的新增 KV 页。每 8 步和首字超期时给最老的预填充请求优先机会。 |
| [显存感知抢占](../src/flexengine/engine/runtime.py) | 先回收闲置前缀。页紧张时按可释放页、预计恢复成本、优先级与冷却期选择未被本步选中的请求。活动槽满时限制准入。重放既有上下文时保持采样器和已发出的事件不变。 |
| [架构成本模型](../src/flexengine/engine/scheduler/cost.py) | 冷启动使用权重字节、KV 读量、线性层数和状态流量估算。按操作类型、预填充量和批量分桶，使用最近 64 个归一化样本的 P95。每 100 步检查低估率，连续两窗超过 15% 切换到 decode-first 排序。可从兼容的历史 trace 标定，观测窗口独立计数。 |

## 3　HTTP 回放与 SLO Goodput

[回放脚本](../src/flexengine/research/experiments/cross_arch.py) 串行启动 7 × 2 个服务。每组独立预热 1 次，再回放 3 短、3 长共 6 条请求，计划到达时间为 0、1、2、500、501、502 ms。每条最多输出 6 个 token。活动上限 2，步预算 64 token，预填充上限和快照最小间隔均为 32 token，KV 页大小 16，页数 256，混合模型有 4 个快照槽。两种策略都启用前缀复用，均关闭图回放。

[统计口径](../src/flexengine/research/benchmark/statistics.py)要求正常结束、存在非空可见文本、从计划到达至首段文本不超过 2,000 ms、每次可见 SSE 片段间隔不超过 200 ms。只有一个非空片段时只考核首段延迟。拒绝、超时和失败都计入分母。SSE 片段可能包含多个 token。到达窗口固定 1 秒，表中达标数也就是按该窗口计算的 goodput 数值。含排空 goodput 使用完整窗口和排空总时长，单位为请求/秒。

最终回放中，全部 14 组健康检查与请求计数一致，84 条实测请求都完成并达标，14 条预热请求另计。**下表每格左侧为 decode_first，右侧为 state_aware**。每组只有 6 个观测，P99 只用于复核本轮轨迹。

| 模型 | 达标数 | 含排空 goodput | 首字 P99 (ms) | 最长 SSE 间隔 (ms) | 节省预填充 token |
|---|---:|---:|---:|---:|---:|
| Qwen3-4B | 6 / 6 | 4.405 / 4.399 | 606.65 / 634.88 | 66.63 / 66.70 | 480 / 480 |
| Qwen3-8B | 6 / 6 | 4.178 / 5.287 | 699.15 / 471.40 | 70.19 / 57.15 | 480 / 480 |
| Qwen3.5-0.8B | 6 / 6 | 3.771 / 3.691 | 944.41 / 1249.96 | 70.90 / 75.55 | 352 / 352 |
| Qwen3.5-4B | 6 / 6 | 3.038 / 3.056 | 1250.24 / 1596.62 | 96.98 / 97.95 | 352 / 352 |
| Qwen3.5-9B | 6 / 6 | 3.341 / 2.780 | 1043.46 / 1715.90 | 81.16 / 97.82 | 352 / 352 |
| OLMo Hybrid 7B | 6 / 6 | 3.468 / 3.650 | 1094.94 / 1341.17 | 93.32 / 78.77 | 352 / 352 |
| Nemotron Nano 9B v2 | 6 / 6 | 4.722 / 3.796 | 745.66 / 1320.43 | 69.58 / 86.91 | 352 / 352 |

**本轮的差异。** 两种策略各命中 28 次、各少算 2,720 个预填充 token。状态感知策略在 Qwen3-8B 上的含排空 goodput 较高，Qwen3.5-9B 和 Nemotron 上较低。所有混合模型服务结束测量时都没有未完成的租约或活动槽。短轨迹可以验证正确性和可观测性，尚不能证明哪种策略的稳态吞吐或尾延迟更好。

**曾发现的阻塞。** 初轮 79/84 达标。加强流式统计并更新快照计时后，第二轮 80/84 达标。第二轮 4 条未达标请求的引擎最大 token 间隔为 73.02–98.71 ms，客户端最大间隔却达到 212.81–268.77 ms。检查发现 HTTP 事件循环在同步准入时可能等待 GPU 执行锁。[服务端](../src/flexengine/serving/api/server.py)改用工作线程执行准入与断开取消。按相同计划和阈值复测，最长 SSE 间隔为 97.95 ms。三轮之间改过实现，保留各轮数据供排查，不能当成同一版本的三次独立重复实验。

**成本预测仍需标定。** 最终矩阵从冷启动开始。计入预热后，两种策略分别有 67/232、71/232 步的实际 GPU 时长超过估计。每个独立服务均未达到两个 100 步窗口，未触发在线降级。离线标定的加载和回退条件有独立回归测试。要评价预测覆盖率，应在同一设备上使用独立标定集和更长的留出负载。

## 4　复现与排查

在有兼容 CUDA 版 PyTorch 的项目环境中执行。离线模式要求七个固定 revision 均已下载。全量回归还会加载历史 Qwen2.5 权重。首次下载请移除 `HF_HUB_OFFLINE=1`。

```bash
source .venv/bin/activate
python -m pip install -e '.[dev,triton]'
CUDA_VISIBLE_DEVICES="" python -m pytest -q -m 'not gpu'

HF_HUB_OFFLINE=1 FLEX_RUN_REAL_MODEL_TESTS=1 FLEX_RUN_QWEN3_TESTS=1 \
  FLEX_RUN_HYBRID_TESTS=1 FLEX_RUN_CROSS_ARCH_TESTS=1 \
  python -m pytest -q -s --tb=short
python -m pytest -q tests/gpu/test_triton_paged_attention.py

HF_HUB_OFFLINE=1 flexengine cross-arch --output results/reproduce --port 8080
```

单独验证 Qwen3.5-9B 时可以复用前一轮同设备上的 trace 作为离线标定。新 trace 写到另一个目录。命令中的路径按首次写入空目录的回放结果给出。

```bash
HF_HUB_OFFLINE=1 flexengine serve --port 8080 --model Qwen/Qwen3.5-9B \
  --policy state_aware --attention triton --no-cuda-graph \
  --max-num-seqs 2 --hybrid-state-slots 2 --hybrid-state-backend pool \
  --num-blocks 256 --block-size 16 --hybrid-cache-budget-mib 512 \
  --token-budget 64 --prefill-chunk-size 32 --prefix-cache \
  --checkpoint-policy adaptive --checkpoint-slots 4 --checkpoint-interval 32 \
  --cost-profile results/reproduce/Qwen3.5-9B/decode_first/engine-trace \
  --trace-dir results/calibrated-9b
```

```bash
curl http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
curl http://127.0.0.1:8080/healthz
curl http://127.0.0.1:8080/metrics
```

- 9B 示例的 KV 池为 128 MiB，2 个活动槽和 4 个快照槽共 297 MiB，合计 425 MiB。512 MiB 的显式限制只比较这些预留张量。在线路由到别的模型时要重新核算。
- `/healthz` 中的 `hybrid_state` 区分活动、待回收、快照和空闲槽。服务空闲时保留有效快照正常。关闭服务后 CUDA 上下文退出，整块显存释放。用 `cost_model.offline_samples` 验证历史标定是否载入。导入会校验模型、revision、设备类型、后端、精度、页大小及状态布局。跨硬件型号应重新标定。
- 三轮完整日志分别位于项目下的 `results/cross-arch-32`、`results/cross-arch-32-final`、`results/cross-arch-32-sse`。按目录内的 `模型名/策略名` 查看 `summary.json`、`client_requests.jsonl`、`health.json`、`metrics.prom` 及 `engine-trace/`。通过客户端的 `server_request_id` 关联服务端的 `request_id`，不要跨主机相减时钟。每组预热请求只进入服务端计数。
- 回归日志位于 `logs/5090-32-regression.log`。所有原始日志随工作区保留，Git 只需跟踪[精简结果表](RTX5090_3_2.csv)和本报告。
