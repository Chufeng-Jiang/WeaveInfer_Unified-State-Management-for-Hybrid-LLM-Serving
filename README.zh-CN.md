# WeaveInfer：面向混合架构大语言模型服务的统一状态管理

[English](README.md) · **简体中文** · [混合状态管理](#混合状态管理) · [架构感知调度](#架构感知调度) · [实验结果](#实验结果) · [快速开始](#快速开始) · [运行服务](#创建环境并运行-weaveinfer)

WeaveInfer 是一个单 GPU 大语言模型推理引擎，统一管理 Transformer 与混合模型的 **KV 页、卷积状态和递归状态**。多个请求可以共享前缀，并在生成内容分叉后独立更新状态。调度器结合恢复成本与解码时限，决定下一批可以接纳多少预填充工作。

**5.0** · **4 个模型家族，7 款模型** · [当前验证范围与已知问题](TEST_RESULTS.txt) · [与 vLLM、SGLang 的对比](#flexengine-vs-vllm-vs-sglang)

![请求 A 和 B 共享只读 KV 页，分别更新私有递归状态。调度器判断请求 C 的预填充块能否与两条解码请求一起执行。](docs/figures/hybrid-serving.zh-CN.svg)

*图中的 A 和 B 已从同一段提示词分叉，C 正在等待预填充。若预计耗时和剩余页数允许，调度器就把 C 的一部分加入下一批次，与 A、B 一起执行。*

## 混合状态管理

注意力层从 KV 页读取历史信息，Gated DeltaNet 和 Mamba-2 还会在每一步原地更新递归状态。复用混合模型的前缀时，必须同时恢复**同一 token 边界上的 KV 页和线性状态**。

1. **查找可复用的前缀。** [基数树](src/memory/radix.py)按完整页边界匹配完全相同的 token 序列。[快照管理器](src/memory/checkpoints.py)比较恢复和重算成本，并在淘汰时考虑共享页实际能释放的空间。
2. **隔离分叉后的写入。** A、B 共享编号为 2、5、8 的只读 KV 页，各自使用独立的可写尾页。引擎将卷积和递归状态分别复制到[私有状态槽](src/memory/state_pool.py)。A 更新槽 7 时，B 的槽 11 不受影响。
3. **卸载冷快照。** [冷缓存](src/memory/cold.py)将线性状态异步转移到 CPU 锁页内存，并预取可能用到的快照。KV 页仍驻留 GPU。[状态管理器](src/memory/hybrid.py)在前向成功后提交预留资源，若原地写入失败，则使受影响的状态失效。

**实验验证**　在 [3.5 分层缓存回放](experiment-records/results/validation40/exported-final/tiers.csv)中，Qwen3.5-4B 和 9B 各复用 256 个 token，执行步数均由 72 降至 68。每款模型各发生 3 次冷恢复，8 条请求的输出均与关闭缓存时一致。这组实验没有单独测量预取带来的加速。

## 架构感知调度

新提示词会与正在解码的请求争用 GPU 时间和缓存空间。[调度器](src/scheduler/state_aware.py)结合模型架构和**整个候选批次的预计耗时**，决定接纳多少预填充工作。

| 调度决策 | 判断依据 | 执行动作 |
|---|---|---|
| 下一个执行哪个请求？ | 首字时限、排队时长、可复用 token 数和恢复成本 | 优先处理紧急请求，同时给多次推迟的长提示词留出执行机会。 |
| 请求 C 能加入多少？ | 解码剩余时间、预测步耗时 P95、token 预算和空闲页数 | 若加入 C 会拖慢 A 和 B 的解码，缩小预填充块或推迟执行。 |
| 显存紧张时如何处理？ | 可回收页数、共享关系与预计重放时间 | 先淘汰闲置前缀，仍不足时再选择要抢占的请求。 |

[成本模型](src/scheduler/cost_model/)分别估计注意力、线性算子、MLP、状态读写和固定开销，分开统计冷启动与稳态样本，并用实测步耗时在线校准。启用 `--policy auto` 后，[策略控制器](src/scheduler/controller.py)通过滑动窗口和最短驻留时间减少频繁切换。

**为什么要区分模型大小？** 在每秒 2.5 条请求下，相比 3.2，[3.3 自动调度](docs/experiments/archive/RTX5090_3_3.csv)使 Qwen3.5-9B 的首字延迟 P95 降低 15.8%，却使 4B 升高 29.3%。3.3.1 引入按模型大小区分的调度参数和批量解码。在[重新测量的三版本对照](docs/experiments/archive/FLEXENGINE_3_3_1_CN.md)中，4B 的首字延迟 P95 从 3.3 的 1,112.3 ms 降至 450.6 ms。

### 批次执行

每个进程加载一个模型，由[一个工作线程](src/engine/worker.py)执行连续批处理。[Triton 内核](src/kernels/)通过槽位 ID 更新状态。[Qwen3.5 混合批次](src/kernels/deltanet/packed_qwen.py)让预填充与解码共享计算，[LM Head](src/models/projection.py)跳过无需采样的行。符合条件的解码批次支持 1、2、4、8、16 行 [CUDA Graph 回放](src/execution/graphs/)。

[运行时](src/engine/runtime.py)先提交状态，再通过兼容 OpenAI 的文本补全接口流式返回 token。服务支持请求取消。若发布前发生可恢复的显存不足，引擎最多重放一次。[引擎架构](docs/ARCHITECTURE.zh-CN.md)

## 已验证模型

| 模型 ID | 解码架构 | 可复用状态 |
|---|---|---|
| `Qwen/Qwen3-4B`, `Qwen/Qwen3-8B` | 全注意力 | KV 页 |
| `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-9B` | Gated DeltaNet + 门控注意力 | KV + 快照 |
| `allenai/Olmo-Hybrid-7B` | DeltaNet + 全注意力 | KV + 快照 |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | Mamba-2 + GQA + MLP | KV + 快照 |

[适配器注册表](src/models/registry.py)根据模型配置选择解码器，禁用远程模型代码。[固定权重版本清单](src/models/revisions.py)还包含用于一致性测试的 Qwen2.5 模型。

## 实验结果

[上次 RTX 5090 全量回归](docs/experiments/archive/tests/weaveinfer-5.0-62c243a.txt)通过了 570 项测试，覆盖七款模型。当前版本通过了 500 项 CPU 测试。RTX 3080 Ti Laptop 上的扩展测试有一项 Qwen3.5-4B 混合解码精度检查失败，上一提交在同机也能复现。详见[当前测试记录](TEST_RESULTS.txt)。下列性能数据来自同型号 GPU 上的历史版本。5.0 尚未进行同条件吞吐对比。

### FlexEngine vs. vLLM vs. SGLang

以下数据采集于项目更名前。表格、图表和原始记录沿用当时的名称 **FlexEngine**。

**单张 RTX 5090，BF16，客户端并发 16。** 每条输入 512 token，最多生成 128 token，前缀共享 50%。三款引擎依次独占 GPU，使用同一模型修订和请求轨迹。表中为实际输出吞吐量（tok/s），越高越好。

| 模型 | FlexEngine 4.2.0 | vLLM 0.36.0 | SGLang 1.0.1 |
|---|---:|---:|---:|
| Qwen3.5-0.8B | **1,513.0** | 3,265.6 | 3,533.3 |
| Qwen3.5-4B | **530.7** | 1,350.5 | 1,540.7 |
| Qwen3.5-9B | **610.8** | 944.4 | 936.4 |
| Qwen3-4B | **126.6** | 1,718.7 | 2,012.6 |
| Qwen3-8B | **108.6** | 1,141.9 | 1,223.9 |
| OLMo Hybrid 7B | **367.2** | 786.5 | — |
| Nemotron Nano 9B v2 | **336.4** | 768.4 | 367.1 |

Qwen3.5-9B 上，三方每条请求都生成了 128 个 token。FlexEngine 达到 **610.8 tok/s**，约为两款对照引擎的 65%。Qwen3-8B 在相同条件下差距更大，FlexEngine 为 108.6 tok/s，另外两款引擎均超过 1,100 tok/s。

部分模型会提前结束生成，实际输出长度可能不同。表中“—”表示本次 SGLang 环境不支持 OLMo Hybrid，该项不参与三方比较。

#### 并发升高时，吞吐差距扩大

完整实验覆盖 128/32、512/128、2,048/128 三对输入长度与输出上限，以及 1、4、8、16 四档并发。每组单轮 64 条计时请求。252 组中有 240 组完成，共 15,360 条请求，另有 12 组不受支持。

在三方共同完成的 **72 组**中，FlexEngine 的吞吐均低于两款对照引擎。按配置等权计算吞吐比的几何平均值，FlexEngine 达到 **vLLM 的 39.33%** 和 **SGLang 的 39.86%**。

![各并发下 FlexEngine 相对 vLLM 和 SGLang 的吞吐，从并发 1 的 61.24% 和 59.07% 降至并发 16 的 24.05% 和 26.48%](docs/experiments/throughput-v4.2.svg)

图中 C 为客户端并发数，每档包含 6 款模型 × 3 对长度。100% 表示与对应引擎吞吐相同。单轮结果无法估计跨轮波动。

[完整实验记录](docs/experiments/README.zh-CN.md) · [逐组数据](docs/experiments/archive/RTX5090_phase1/runs.csv) · [离线看板](docs/experiments/archive/RTX5090_phase1/dashboard.html) · [审计摘要](docs/experiments/archive/RTX5090_phase1/audit.json)

### 4.1 · 混合批次缩短首字等待

两款 Qwen3.5 模型分别独占 GPU。每个版本、每款模型独立运行三轮，每轮 1,000 条请求。并发上限 16，突发到达率 12 请求/s，输入 128 token，最多输出 32 token，前缀共享比例 50%。

| 模型 | 首字延迟 P95（ms）| 服务目标达标率 | 达标请求/s | 输出 tok/s |
|---|---:|---:|---:|---:|
| 4B | 6,673.66 → **141.93** | 22.0% → **100%** | 2.504 → 12.000 | 364.19 → 384.00 |
| 9B | 14,478.89 → **179.67** | 10.6% → **100%** | 1.094 → 12.000 | 330.16 → 383.82 |

每格均为 **4.0 → 4.1**。达标要求首段可见文本在 2 秒内到达，后续可见片段间隔不超过 200 ms。9B 混合步平均耗时从 91.80 降至 37.57 ms。这组负载最多提供 384 tok/s，无法据此确定峰值吞吐。[配对数据](docs/experiments/archive/RTX5090_4_1/guarded/paired.csv)

### 4.2 · 解码速度与数值一致性

固定 16 行时，4B 纯解码前向从 10.52 降至 9.56 ms，9B 从 13.99 降至 13.01 ms。端到端吞吐还取决于预填充行的组织方式。下表来自独立的过载实验，到达率提高到 **128 请求/s**，并发、长度、前缀共享比例保持不变，每组单轮 1,000 条。

| 模型 | 4.2 打包模式 | 4.1 → 4.2 HTTP 吞吐（tok/s）| 变化 | 4.2 Top-1 一致数 |
|---|---|---:|---:|---:|
| 4B | grouped (默认) | 631.50 → 542.71 | −14.06% | 620/620 |
| 4B | fast | 631.50 → 711.84 | +12.72% | 614/620 |
| 9B | fast (默认) | 576.80 → 613.49 | +6.36% | 620/620 |

4B 默认模式保留每个请求的投影形状和递归顺序，代价是混合步耗时增加。表中一致数来自独立的固定输入测试，只衡量与未打包参考路径的差异。过载时，即使是最快的 4B 配置，也仅有 64/1,000 条请求达标。

[纯解码](docs/experiments/archive/RTX5090_4_2/decode.csv) · [HTTP](docs/experiments/archive/RTX5090_4_2/throughput.csv) · [数值检查](docs/experiments/archive/RTX5090_4_2/precision.csv)

## 快速开始

从 FlexEngine 升级时，请先在项目环境中执行 `python -m pip uninstall flexengine-runtime`，再按下方步骤安装。Python 导入、命令行和基准测试引擎名统一使用 `weaveinfer`。环境变量前缀改为 `WEAVEINFER_`，Prometheus 指标前缀改为 `weaveinfer_`。更名后的实验请新建测试清单。

使用 Linux 或 WSL2、Python 3.10 及以上版本，并安装与 GPU 兼容的 CUDA 版 PyTorch。在仓库根目录运行以下命令。首次启动需能下载固定版本的模型权重，或提前准备好 Hugging Face 缓存。

```bash
python -m pip install -e '.[dev,triton]'
weaveinfer check-env
weaveinfer serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 4 --hybrid-state-slots 4 \
  --prefill-chunk-size 256 --token-budget 512 --trace-dir results/first-trace
```

在另一个终端检查服务状态并发起流式请求。

```bash
curl -fsS http://127.0.0.1:8080/readyz
curl -N http://127.0.0.1:8080/v1/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

通过 `GET /healthz` 查看调度和缓存计数，`GET /metrics` 获取 Prometheus 指标，`DELETE /v1/requests/{request_id}` 取消请求。队列满返回 429，工作线程不可用返回 503。出现 `trace_error` 时，追踪数据可能不完整。服务只提供文本补全，未内置鉴权，请在可信网络中使用。

### Qwen3.5 加速配置

<details>
<summary>展开 Qwen3.5-9B 混合批次、CUDA Graph 与分层快照启动示例</summary>

复用 8080 端口前先停止上一个服务，并根据可用显存调整缓存池容量。

```bash
weaveinfer serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-9B \
  --policy auto --attention triton --cost-microbench --cuda-graph --hybrid-kernels \
  --packed-prefill --prefix-cache --checkpoint-policy adaptive --checkpoint-slots 4 \
  --checkpoint-interval 64 --cold-slots 4 --max-num-seqs 16 --hybrid-state-slots 16 \
  --max-model-len 2048 --num-blocks 2048 --prefill-chunk-size 256 --token-budget 512
```

- 启用 `--packed-prefill` 后，`--packed-numerics auto` 为 4B 选择 grouped，为 9B 选择 fast。[执行条件检查](src/execution/capabilities.py)会核对实际位置、token 数和行顺序。
- 使用 `--cost-microbench` 标定硬件，或用 `--cost-profile DIR` 加载兼容的追踪数据。新追踪请使用独立目录。
- 冷快照中的递归状态默认使用 FP32。BF16 和 INT8 能减少主机内存占用，但可能改变贪心解码结果。[压缩实验](experiment-records/results/validation40/exported-final/compression.csv)

</details>

默认参数、调度策略和注意力后端见 [EngineConfig](src/core/config.py) 和 `weaveinfer serve --help`。使用 FlashInfer 需安装 `flashinfer` 可选依赖。

## 基准与测试

预览 [252 组测试矩阵](benchmarks/configs/phase1.json)。此命令使用当前安装的 WeaveInfer 版本，不加载权重，也不启动服务。采集、续跑、校验与生成报告的步骤见[基准指南](benchmarks/configs/README.md)。

```bash
weaveinfer benchmark run --config benchmarks/configs/phase1.json --dry-run
```

<details>
<summary>展开 HTTP 回放与独立三轮冒烟测试示例</summary>

对上方已经启动的 4B 服务回放请求。

```bash
weaveinfer benchmark replay --url http://127.0.0.1:8080/v1/completions \
  --model Qwen/Qwen3.5-4B --requests 20 --concurrency 2 --workload w1 \
  --max-output-tokens 32 --output results/client
```

使用自动管理服务的套件前，请先停止现有服务，确保 GPU 空闲并使用新的输出目录。

```bash
weaveinfer production plan --engine weaveinfer --model Qwen/Qwen3.5-4B \
  --concurrency 4 --input-length 128 --output-length 32 --prefix-share 50 \
  --arrival burst --pressure low --requests 16 --repeats 3 --smoke --output results/example.jsonl
weaveinfer suite results/example.jsonl --smoke --output results/example --rate 8
weaveinfer production analyze results/example --output results/example-report
```

使用 [Benchmark 指南](benchmarks/configs/README.md) 中的 `weaveinfer benchmark capacity` 和 `decode` 分别测量持续吞吐与纯解码性能。用 `compare-capacity` 或 `compare-serving` 对照已保存的结果。

用 `weaveinfer compare-versions --help` 查看当前代码的 CUDA Graph 开关对照参数，用 `weaveinfer soak --help` 查看生命周期压力测试选项。[性能分析指南](docs/PROFILING.zh-CN.md)

</details>

### 验证安装

```bash
ruff check src scripts tests
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -m pytest -q -m 'not gpu'
# 在单张 CUDA GPU 上运行全量测试，需提前准备权重及 FlashInfer
bash scripts/test_all.sh -q
```

[全量回归](scripts/test_all.sh)需要七款模型的权重、Qwen2.5 测试权重以及 FlashInfer。[手动 CPU 工作流](.github/workflows/ci.yml)还会在仓库外检查 wheel 安装结果。

[文档目录](docs/README.zh-CN.md) · [架构](docs/ARCHITECTURE.zh-CN.md) · [中文快速开始](docs/QUICK_START.zh-CN.md) · [English experiments](docs/experiments/README.md) · [中文实验记录](docs/experiments/README.zh-CN.md) · [测试结果](TEST_RESULTS.txt)

## 创建环境并运行 WeaveInfer

本机安装步骤见下文。使用容器时请按 [Docker 启动指南](docs/QUICK_START.zh-CN.md#docker) 操作。执行 `weaveinfer export-env` 即可[导出当前服务依赖](docs/QUICK_START.zh-CN.md#导出运行环境)，无需安装 vLLM 或 SGLang。

以下命令在本机启动 **Qwen3.5-4B 文本补全服务**。需要 Linux x86_64 或 WSL2、Git、curl、uv 和支持 CUDA 13.2 的 NVIDIA 驱动。已在 16 GiB RTX 3080 Ti Laptop GPU 上验证。首次加载需要从 Hugging Face 下载指定版本的模型，已有缓存时可以直接使用。

[运行依赖](data/environment/runtime/requirements.txt) · [已验证的软硬件环境](data/environment/runtime/system.json) · [实验记录归档](experiment-records/README.md)

### 1. 创建环境

如果已经在项目根目录，跳过前两行。若尚未安装 uv，可先用 `python3 -m pip install --user uv` 安装，并确保 `~/.local/bin` 在 `PATH` 中。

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

### 2. 在第一个终端启动服务

确认 `weaveinfer check-env` 的 `gpu` 字段显示显卡名称。此配置允许两个并发请求，每个请求最多 2,048 个 token（含输入和输出）。请保持终端开启。

```bash
weaveinfer serve --host 127.0.0.1 --port 18080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 2 --hybrid-state-slots 2 \
  --num-blocks 256 --max-model-len 2048 --prefill-chunk-size 256 --token-budget 512
```

服务只监听本机，未启用身份验证。运行环境使用 Triton 注意力。未安装可选的 `causal-conv1d` 和 `flash-linear-attention` 时，部分混合算子会使用较慢的 PyTorch 实现。

### 3. 在第二个终端发送请求

模型加载完成后执行以下命令。第一条应返回 `"ready":true`，第二条会逐步输出文本。

```bash
curl -fsS http://127.0.0.1:18080/readyz
curl -fsSN http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-4B","prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

看到 `data: [DONE]` 表示请求结束。回到第一个终端按 **Ctrl+C** 停止服务并释放显存。下次启动只需在项目根目录执行 `source .venv/bin/activate`，再运行第 2 步。
