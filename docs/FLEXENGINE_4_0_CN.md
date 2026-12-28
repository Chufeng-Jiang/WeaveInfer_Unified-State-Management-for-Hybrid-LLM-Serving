# FlexEngine 3.5 与 4.0 的实现和 RTX 5090 验证

单卡验证覆盖七款模型。经校验的 HTTP 性能数据共 22 组、52 轮、7,312 条请求，另有独立的稳定性与算子采样。Qwen3.5-4B 和 9B 各做了 3 次独立启动、每次 1,000 条请求的 FlexEngine 4.0 正式测试。跨引擎对照、缓存质量、压力、到达率和断连采用独立的小样本实验。不能据此宣称全矩阵通过或已经达到生产环境的容量要求。

## 1. 本次实现

| 阶段 | 运行时行为和检查入口 |
|---|---|
| 3.3.2 | 将 attention、linear、MLP、状态搬移和额外开销分别估计，再用实际 step 校准。支持硬件微基准和历史 profile 兼容性检查。 |
| 3.4.0–3.4.2 | 中间 prefill 可跳过词表投影。Triton decode 直接读写状态槽，支持 Gated DeltaNet、卷积更新、归一化和门控。可切回原生执行并独立采集算子统计。 |
| 3.4.3–3.4.4 | 纯 decode 可用 1/2/4/8/16 桶、动态槽号和块表，混合步与超出上限的批次走 eager。涵盖 OLMo Hybrid 和 Nemotron Mamba-2。历史实现与对照见 [3.4 报告](FLEXENGINE_3_4_CN.md) 和提交 `9a546c9`。 |
| 3.5.0 | [冷热状态存储](../src/flexengine/engine/kv_cache/cold.py) 和 [快照管理](../src/flexengine/engine/kv_cache/checkpoints.py) 处理卸载、预取、恢复和失效。 |
| 3.5.1 | 支持 FP32、BF16 和带逐行 FP32 scale 的对称 INT8 冷递归状态。活动槽仍用 FP32。 |
| 3.5.2 | [压缩前缀树](../src/flexengine/engine/kv_cache/radix.py) 跟踪精确 token 分支、快照和共享 KV 引用。按实际有机会回收的物理页选择淘汰对象。 |
| 4.0 | [规划与分析](../src/flexengine/research/benchmark/production.py)、[受管服务](../src/flexengine/research/experiments/managed.py)、[批量执行](../src/flexengine/research/experiments/suite.py)、[引擎指标](../src/flexengine/research/analysis/production_engine.py) 和 [稳定性测试](../src/flexengine/research/experiments/soak.py) 使用同一套模型版本和工作负载定义。 |

### 冷热状态如何协作

1. 每个模型进程有独立索引。KV 页保留在 GPU。每个快照同时持有不可变的 KV 引用和该边界的卷积、递归状态，读取时必须严格匹配 token 并保留至少一个 prompt token 重算 logits。
2. 热槽承载活动请求和 GPU 快照。热快照降级时，复制流先打包至专用 GPU 缓冲区，再异步写入预分配的 CPU 锁页内存。计算流可在打包结束后重用热槽。通过 CUDA 事件保证跨流顺序，不需要每次复制都让主机等待。
3. 根据排队请求的匹配前缀，最多预取两个不同冷快照。分支不再需要时撤销预取。错过预取可按需读取。恢复到请求私有槽后才继续计算。没有 CUDA 的单测使用同步路径。
4. 自适应策略记录重复分支，对齐到完整 KV 页后可在大块预填充中增加一个检查点。预测的重算成本不超过恢复成本时跳过该匹配。热、冷容量分别受槽数和总条目上限约束。固定间隔策略按访问顺序选择容量淘汰对象。
5. 自适应价值以预计节省的毫秒数除以 GPU 占用。收益扣除保存和恢复时间，只计相较可用父前缀多节省的重算量，并按 60 秒半衰期和当前 deadline 折减。共享页按快照引用分摊，冷快照只计仍驻留的 KV。物理页紧张时按可共同释放页面的拥有者分组，排除活动请求仍持有的页。
6. 修复了多个请求共享最后可用页时反复抢占的问题，也补上等待队列清空后的预取清理。回归见 [运行时测试](../tests/integration/test_hybrid_runtime.py)。

服务默认 `--cold-slots 0`。需要显式打开 prefix cache 和 pooled state。启用后默认使用 FP32 和预取。可用 `--no-cold-prefetch` 测试按需恢复。下面是一个 8 并发的启动示例。

```bash
flexengine serve --host 127.0.0.1 --model Qwen/Qwen3.5-4B --port 8080 \
  --policy auto --attention triton --cost-microbench --hybrid-kernels --cuda-graph \
  --prefix-cache --checkpoint-policy adaptive --checkpoint-slots 4 --checkpoint-interval 64 \
  --cold-slots 4 --cold-dtype fp32 --cold-prefetch --max-num-seqs 8 --hybrid-state-slots 8 \
  --prefill-chunk-size 256 --token-budget 512 --block-size 16 --num-blocks 256 --max-model-len 2048
```

## 2. 冷状态占用与质量

[质量实验](../tests/gpu/test_cold35_gpu.py) 使用一条中文和一条英文序列。每条预填充 512 tokens 后做一次冷存储往返，再固定后续 160 个输入 token，按相同批形与热状态路径逐位置比较。下表的 Top-1 表示最高分 token 与热状态一致的比例。每个模型的分母为 320，不能直接外推为任务准确率或长对话质量。

| 冷递归格式 | CPU 每槽 MiB | 每槽节省 | ≥2 冷槽时 GPU 暂存 MiB | 4B Top-1 | 9B Top-1 |
|---|---:|---:|---:|---:|---:|
| FP32 | 49.500 | 0 | 148.500 | 100% | 100% |
| BF16 | 25.500 | 48.48% | 76.500 | 94.38% | 95.63% |
| INT8 | 13.875 | 71.97% | 89.625 | 85.31% | 79.69% |

卷积保持 BF16。INT8 每槽含 0.375 MiB 的 scale。GPU 暂存含一个卸载缓冲区、至多两个恢复缓冲区和 INT8 需要的 48 MiB 临时工作区。质量测试只配置一个冷槽，故 [compression.csv](RTX5090_4_0/compression.csv) 中的实测暂存比表中少一行。节省比例仅适用于 CPU 冷槽，不能当作整卡显存节省。**FP32 的两次测试都得到零最大 logits 误差，建议继续作为默认值。BF16 和 INT8 只适用于明确接受误差的实验。**

[分层回放实验](RTX5090_4_0/tiers.csv) 另用 1 个热槽、3 个冷槽和四条分支构造命中。每个模型 8/8 请求与关闭缓存时的输出相同，发生 3 次卸载和 3 次冷恢复，3 次预取均及时完成。每个模型复用 256 tokens，执行步数从 72 降至 68。验证了传输路径，尚未分离出预取本身的端到端加速比例。

## 3. 测试环境和口径

- 单张 NVIDIA GeForce RTX 5090 32 GB，驱动 595.99.02。FlexEngine 使用 Python 3.12.16、PyTorch 2.14.1+cu130、Transformers 5.19.0。每次启动一个本地服务，以固定的 [模型修订号](../src/flexengine/inference/models/revisions.py) 加载 BF16 权重。使用流式 `/v1/completions` 和贪心解码。
- 4.0 使用 auto、硬件标定、Triton attention、选择性 LM Head、纯 decode CUDA Graph。混合模型另开槽索引 kernel、4 个 GPU 热快照、4 个 CPU FP32 冷快照和预取。每步预算 512，每请求预填充上限 256，页长 16，快照间隔 64，活动槽数等于并发上限。
- 历史 3.2 使用 `d3df7eb` 的源代码、state_aware 和混合 eager 路径。此环境没有可选的 FLA 或 causal-conv1d，使用原生回退路径。版本差异包括调度、算子、图和缓存，不能全部归因于 3.5。
- vLLM 0.36.0 和 SGLang 0.5.23 分别运行在独立环境。Qwen3.5 只测语言部分，递归状态指定 FP32，显存比例均为 0.80。vLLM 开 prefix caching，SGLang 用 Triton attention 并关闭 prefill graph。第三方引擎各自管理页池，低压设置不保证物理页数相同。中高压规划分别映射到字节和 token 上限，需另行验证实际分配。
- 按模型 tokenizer 构造等长合成文本，公共 token 数是输入长度乘共享比例后向下取整，分叉位置的 token 互不相同。相同种子、预热、到达时间和输入以 SHA-256 配对，保留提前结束。每轮串行预热两条，不计入结果。每轮用不同种子。
- TTFT 从计划到达至首个非空文本，包含客户端排队。另报等待并发名额的时间与获得名额后至首字的时间。SLO 要求成功完成、TTFT ≤ 2,000 ms 且每个非空 SSE 文本间隔 ≤ 200 ms。SSE 一帧可能包含多个 token。仅 FlexEngine 的服务端 trace 能给出这里的逐 token ITL。
- 输出吞吐按引擎记录的实际生成 token 数计算，SLO Goodput 按达标请求数计算。两者分母均取每轮到达窗口与含排空耗时中的较大值，再跨轮求和。延迟分位数由原始样本合并计算。失败和超时保留在请求分母，不参与无故障加速比。服务启动、权重加载、预热与离线统计不计时。
- 引擎级指标仅统计按请求 ID 匹配的执行步。显存利用率以采样到的 PyTorch 最大 allocated 除以设备总量，不能替代进程总显存或 GPU 计算利用率。预测误差是 step 时间的平均绝对误差。空白列代表没有该项观测。

## 4. 实测结果

### 4.1 独立启动的正式测试

并发上限 16，输入 128，输出上限 32，共享 50%，低 KV 压力，每 1.333 秒一批 16 条，目标 12 请求/秒。每个模型三轮共 3,000 条，种子为 42、2042 和 4042。这个负载在每次生成 32 个 token 时需要 384 tokens/s。

| 模型 | 成功 | 实际输出 tokens | tokens/s | 三轮吞吐变异系数 | SLO 达标率 | Goodput 请求/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B | 3,000/3,000 | 96,000 | 364.19 | 2.91% | 660/3,000（22.0%） | 2.50 |
| Qwen3.5-9B | 3,000/3,000 | 95,955 | 330.16 | 2.00% | 318/3,000（10.6%） | 1.09 |

| 模型 | TTFT P50/P95/P99 ms | 服务端 token ITL P50/P95/P99 ms | 客户端等待 P95 ms | 发送后首字 P95 ms |
|---|---:|---:|---:|---:|
| 4B | 2,916.62 / 6,673.66 / 7,026.82 | 17.75 / 108.41 / 132.25 | 6,518.70 | 224.41 |
| 9B | 6,584.23 / 14,478.89 / 15,693.30 | 21.33 / 128.96 / 150.21 | 14,355.55 | 272.06 |

**瓶颈是给定并发上限下的到达速率超过实际处理能力。** 4B 和 9B 分别有 2,223 和 2,610 条请求在获取客户端并发名额前已经超过 2 秒。按获得名额后开始计时，超过 2 秒的分别只有 0 和 3 条。这里仍以计划到达时间评估 SLO。各列分位数单独计算，不能相减来估算单个请求的处理时间。

两款模型每轮命中率均为 98.4%，每轮复用 62,976 个 token，三轮各复用 188,928 个。未发生抢占或冷恢复。4B 采样显存利用率约 30.00%，各轮预测 MAE 为 1.44–2.65 ms。9B 对应约 57.91%，MAE 为 2.54–3.54 ms。以上结果适用于单一热门前缀和短输入。

### 4.2 跨引擎对照与七模型覆盖

并发上限 4，128/32，共享 50%，低 KV 压力，突发到达率 8 请求/秒。每个模型与引擎组合在同一服务进程连续测三轮，每轮 16 条，均成功完成。表中 P95 的单位是毫秒。每轮到达窗口 2 秒，若都生成满 32 个 token，计入窗口的最高值为 256 tokens/s，因此不能用这组结果推断峰值性能。

| Qwen3.5 | 引擎 | 实际输出 tokens | tokens/s | TTFT P95 | SSE 间隔 P95 | SLO 达标 | Goodput 请求/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 4B | FlexEngine 3.2 | 1,536 | 39.39 | 9,027.85 | 118.04 | 12/48 | 0.31 |
| 4B | FlexEngine 4.0 | 1,536 | 210.87 | 651.05 | 12.23 | 48/48 | 6.59 |
| 4B | vLLM | 1,515 | 252.50 | 94.85 | 6.91 | 48/48 | 8.00 |
| 4B | SGLang | 1,421 | 210.47 | 1,616.27 | 6.90 | 48/48 | 7.11 |
| 9B | FlexEngine 3.2 | 1,536 | 40.25 | 8,267.01 | 96.91 | 12/48 | 0.31 |
| 9B | FlexEngine 4.0 | 1,536 | 165.29 | 1,155.71 | 18.25 | 48/48 | 5.17 |
| 9B | vLLM | 1,536 | 256.00 | 95.29 | 11.87 | 48/48 | 8.00 |
| 9B | SGLang | 1,440 | 240.00 | 108.79 | 11.26 | 48/48 | 8.00 |

相对 3.2，4B 和 9B 的输出吞吐分别提升 435.39% 和 310.67%。相对 vLLM，分别低 16.49% 和 35.44%。4B 与 SGLang 吞吐接近，SGLang 的达标请求速率更高。9B 比 SGLang 低 31.13%。第三方引擎有提前结束的样本，实际输出数已经列出。未做第三方长时间或多次独立重启对照。

4.0 的两个 Qwen3.5 模型各有 75% 请求命中快照，各复用 2,304 tokens。这组工作负载的单一共享前缀可留在 GPU，两个模型都没有冷恢复。3.2 在这组分支位置没有命中。七模型短测后修复了共享页紧张时的抢占进度问题，后续压力和正式组包含该修复。

| 其余 FlexEngine 4.0 模型 | tokens/s | TTFT P95 ms | SLO 达标 |
|---|---:|---:|---:|
| Qwen3-4B | 153.79 | 1,277.34 | 48/48 |
| Qwen3-8B | 117.38 | 2,375.21 | 39/48 |
| Qwen3.5-0.8B | 256.00 | 447.44 | 47/48 |
| OLMo Hybrid 7B | 177.35 | 978.67 | 48/48 |
| Nemotron Nano 9B v2 | 175.15 | 975.13 | 48/48 |

### 4.3 到达率、抢占和回放

单独以 16 并发、128/32、50% 共享和低压测试 6 与 12 请求/秒。每个模型、每档 160 条，独立启动一次。校验脚本逐条比对提示词、种子和预热内容，只改变突发间隔。短测的排队时间不会像千条实验那样累积，不能混入正式统计。

| 模型 | 请求/s | tokens/s | 客户端等待 P95 ms | TTFT P95 ms | SLO 达标 | Goodput 请求/s |
|---|---:|---:|---:|---:|---:|---:|
| 4B | 6 | 192.00 | 7.23 | 954.69 | 160/160 | 6.00 |
| 4B | 12 | 317.58 | 3,453.99 | 3,586.45 | 41/160 | 2.54 |
| 9B | 6 | 192.00 | 7.08 | 935.44 | 159/160 | 5.96 |
| 9B | 12 | 327.93 | 2,695.36 | 2,774.48 | 89/160 | 5.70 |

在相同输入上，降低到达率减少了等待时间，两款模型的达标请求速率均提高。6 请求/秒时的 192 tokens/s 受发送速率限制。对这种负载，可以从每秒 6 条开始做容量测试，再用千条重复实验确认 6 到 12 之间的可持续速率。

压力组固定 4B、并发 4、512/32、无前缀共享，Poisson 到达率 6 请求/秒。中压和高压均为 12/12 成功，达标请求却从 9 条降至 2 条。恢复耗时从抢占开始，包含重新排队，直到恢复被抢占时的缓存进度。样本只有 3 和 7 次，P95 仅用于定位问题。

| KV 压力 | 页数 | tokens/s | TTFT P95 ms | 抢占次数 | 恢复 P95 ms |
|---|---:|---:|---:|---:|---:|
| 中 | 109 | 101.69 | 2,176.62 | 3 | 413.15 |
| 高 | 68 | 54.67 | 5,276.59 | 7 | 1,274.14 |

高压下重算 528 tokens。9B 另做一次 512/32、共享 75%、并发 4、低压的 [24 条到达时间回放](../data/config/rtx5090_v40_trace.json)。24/24 达标，126.83 tokens/s，TTFT P95 为 627.55 ms，快照命中率 87.5%，有效复用 8,064 tokens。复用了先前压力实验的到达偏移，文本按本次长度和共享率重新构造。

### 4.4 稳定性与算子采样

- [稳定性记录](RTX5090_4_0/soak.csv) 覆盖 4B 的 10 轮 INT8 冷状态扰动。60 条正常请求完成，10 条在有输出后主动断连并在服务端确认取消，10 条非法请求被拒绝。每轮排空后无未归属的 KV 页、状态槽、待处理租约或重复释放。共卸载 78 次、恢复 30 次，5 次预取均命中。该短测只验证生命周期，不提供多日运行稳定性或 INT8 生成质量保证。
- [纯解码五档实测](RTX5090_4_0/decode.csv) 在 1/2/4/8/16 批量下各执行 18 步，并在每组排除前三步后计时。相同输入下，直接按槽执行和图回放相对原生 BF16 的 Top-1 一致数，4B 均为 552/558，9B 均为 556/558。改变算子和批形可能改变接近并列的 token 选择。此处比较的是不同解码路径，与单一解码路径下 FP32 冷恢复的逐位比较相互独立。
- [独立 profiler 记录](RTX5090_4_0/profile.csv) 覆盖 4B、并发 4、128/4、1 次预热、4 条正式采样请求。7 个测量步累计 26,425 次 GPU kernel 执行。三个纯解码图回放步的实际批量为 3、2、1，设备 kernel 分别为 1,487、1,487、1,435 次，主机侧观察到的 launch API 分别是 11、11、7 次。图回放一次仍会执行多个设备 kernel。采样会干扰计时，未纳入性能对照。

## 5. 规划范围与复现

完整矩阵有 7 款模型、4 个引擎、6 个并发值（1/2/4/8/16/32）、5 个输入长度（128/512/2048/4096/8192）、3 个输出上限（32/128/256）、5 个共享率（0/25/50/75/90%）、3 种到达方式（Poisson、burst、trace）和 3 档 KV 压力。共 **113,400** 组。按 32,607 MiB 预算、3,072 MiB 预留、4 个热快照及 BF16 权重估算，110,520 组通过筛选，2,880 组超限。通过筛选的组合若各跑三轮、每轮千条，共需 331,560,000 条请求。**这里只生成并核对了全量计划，未执行全部组合。**

以单请求占满输入和输出所需页数乘并发作为基数。低、中、高压分别按基数的 1.25、0.8、0.5 倍向上取整，至少能容纳一条完整请求。规划器另计混合状态、权重和预留，不能保证外部引擎支持每款模型，也不能消除编译、图捕获、临时缓冲或分配器造成的 OOM。建议逐模型执行并留存失败尝试。

在已安装本项目、CUDA 依赖和对应模型快照的 Linux 环境中运行。将 `HF_HOME` 指向 Hugging Face 缓存父目录，`VLLM_PYTHON` 和 `SGLANG_PYTHON` 分别指向可直接启动这两个引擎的 Python 解释器。提交历史包含 3.2 版本时，可在仓库根目录执行下列命令。使用新的输出目录，套件会自行管理空闲的本地 8080 端口。

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p results/baselines/d3df7eb logs
git archive d3df7eb src | tar -x -C results/baselines/d3df7eb
flexengine production plan --output results/full40.jsonl

# 两个独立重启的正式配置
pair=(--model Qwen/Qwen3.5-4B Qwen/Qwen3.5-9B --input-length 128 \
      --output-length 32 --prefix-share 50 --arrival burst --pressure low)
flexengine production plan "${pair[@]}" --engine flex4 --concurrency 16 --output results/formal.jsonl
flexengine suite results/formal.jsonl --output results/formal40 --hub "$HF_HOME/hub" --rate 12 --keep-going

# 两个负载点各跑一次，核对提示词与种子
flexengine production plan "${pair[@]}" --engine flex4 --concurrency 16 --requests 160 \
  --repeats 1 --smoke --output results/rates.jsonl
for rate in 6 12; do
  flexengine suite results/rates.jsonl --output "results/rates40/rate$rate" \
    --hub "$HF_HOME/hub" --smoke --rate "$rate" --keep-going
done

# 四引擎的短对照
flexengine production plan "${pair[@]}" --engine flex4 flex32 vllm sglang --concurrency 4 \
  --requests 16 --repeats 3 --smoke --output results/cross.jsonl
flexengine suite results/cross.jsonl --smoke --output results/probe40 --hub "$HF_HOME/hub" \
  --baseline results/baselines/d3df7eb --vllm-python "$VLLM_PYTHON" \
  --sglang-python "$SGLANG_PYTHON" --rate 8 --timeout 75 --keep-going

# 其余五款模型
flexengine production plan --engine flex4 --model Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3.5-0.8B \
  allenai/Olmo-Hybrid-7B nvidia/NVIDIA-Nemotron-Nano-9B-v2 --concurrency 4 --input-length 128 \
  --output-length 32 --prefix-share 50 --arrival burst --pressure low --requests 16 --repeats 3 \
  --smoke --output results/other.jsonl
flexengine suite results/other.jsonl --smoke --output results/probe40 --hub "$HF_HOME/hub" \
  --rate 8 --timeout 75 --keep-going
flexengine production analyze results/probe40 --output results/cross-report
```

另外三组诊断采用以下配置。trace 需要与请求数完全一致、单调非负的纳秒偏移，以及覆盖最后偏移的到达窗口。随库示例只有 24 条，千条正式 trace 需提供对应长度的原始记录。

```bash
diag=(--engine flex4 --concurrency 4 --smoke --repeats 1)
flexengine production plan "${diag[@]}" --model Qwen/Qwen3.5-4B --input-length 512 \
  --output-length 32 --prefix-share 0 --arrival poisson --pressure high medium --requests 12 \
  --output results/stress.jsonl
flexengine suite results/stress.jsonl --hub "$HF_HOME/hub" --output results/stress40 \
  --smoke --rate 6 --timeout 35 --keep-going

flexengine production plan "${diag[@]}" --model Qwen/Qwen3.5-9B --input-length 512 \
  --output-length 32 --prefix-share 75 --arrival trace --pressure low --requests 24 \
  --output results/trace.jsonl
flexengine suite results/trace.jsonl --hub "$HF_HOME/hub" --output results/stress40 \
  --smoke --trace data/config/rtx5090_v40_trace.json --timeout 75

flexengine production plan "${diag[@]}" --model Qwen/Qwen3.5-4B --input-length 128 \
  --output-length 4 --prefix-share 50 --arrival burst --pressure low --requests 4 \
  --output results/profile.jsonl
flexengine suite results/profile.jsonl --hub "$HF_HOME/hub" --output results/kernels40 \
  --smoke --profile-kernels --warmup 1 --rate 4
```

冷存储和稳定性测试使用独立服务。先运行下方的两组 GPU 测试，再启动专用服务。

```bash
FLEX_RUN_COLD_QUALITY=1 python -m pytest -qs tests/gpu/test_cold35_gpu.py > logs/cold35.log
FLEX_RUN_COLD_QUALITY=1 python -m pytest -qs tests/gpu/test_tier35.py > logs/tier35.log
flexengine serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-4B \
  --policy auto --attention triton --cuda-graph --prefix-cache --hybrid-kernels --cost-microbench \
  --token-budget 512 --prefill-chunk-size 256 --num-blocks 256 --max-model-len 1024 \
  --max-num-seqs 2 --hybrid-state-slots 2 --checkpoint-policy fixed --checkpoint-interval 64 \
  --checkpoint-slots 2 --cold-slots 4 --cold-dtype int8
```

在另一终端执行下列命令。测试完成后即可停止该专用服务，导出不需要 GPU。

```bash
flexengine soak --url http://127.0.0.1:8080 --model Qwen/Qwen3.5-4B --cycles 10 \
  --concurrency 4 --output results/validation40/soak/report.json
# 停止前述专用服务后，在空闲 GPU 上生成包含五个图桶的回归日志
FLEX_RUN_SCHEDULER_TESTS=1 FLEX_RUN_QWEN3_TESTS=1 FLEX_RUN_CROSS_ARCH_TESTS=1 \
  FLEX_RUN_REAL_MODEL_TESTS=1 FLEX_RUN_HYBRID_TESTS=1 FLEX_RUN_COLD_QUALITY=1 \
  python -m pytest -qs --tb=short tests/unit tests/integration tests/gpu/test_*.py > logs/final40.log 2>&1
python scripts/export_validation40.py --output results/audited40
```

`suite --resume` 会校验计划、源码、模型版本、外部引擎版本或基线、输入 trace 和聚合文件摘要。已完成的不同配置不会互相覆盖，未完成的配置使用新尝试目录。更改源码后应换用新目录。本次部分早期短测通过相同的受管服务和 HTTP 客户端直接执行，未写入套件的完成标记。分析器对这些数据同样核对原始请求、预热计数、逐轮摘要和工作负载指纹。

## 6. 可复核的产物

- [各配置及 P50/P95/P99](RTX5090_4_0/runs.csv)、[逐轮记录和种子](RTX5090_4_0/rounds.csv)、[六组配对](RTX5090_4_0/comparisons.csv)。
- [每次服务启动的缓存、显存、抢占、预测误差与图回放](RTX5090_4_0/engine.csv)、[独立 profiler](RTX5090_4_0/profile.csv)。
- [冷存储质量](RTX5090_4_0/compression.csv)、[分层回放](RTX5090_4_0/tiers.csv)、[稳定性](RTX5090_4_0/soak.csv)。
- [校验与导出脚本](../scripts/export_validation40.py) 从本地 `results/{probe40,stress40,formal40,rates40,kernels40,validation40}` 和 `logs/{cold35,tier35}.log` 读取原始文件。若有 `logs/final40.log`，会额外导出五档纯解码结果。全回归还使用早期 Qwen2.5 测试权重和 FlashInfer。仓库只保留精简数据、回放到达偏移和复现代码。

本地 CPU 回归为 391 项通过。远端 RTX 5090 上显式包含全部 GPU 测试，454 项通过，耗时 159.88 秒，有两条 SWIG 类型弃用警告。Ruff 和 Git 差异空白检查均通过。
