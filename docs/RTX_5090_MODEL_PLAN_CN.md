# FlexEngine 模型选型与单卡容量计划

> **3.2 实施更新**　七款模型已接入并在 RTX 5090 上验证。本文保留选型和设计时的基线。实际支持范围、测试结果与启动参数见 [3.2 验证报告](FLEXENGINE_3_2_CN.md)。

**RTX 5090 · 32,607 MiB（此前实例读数） · 单模型 BF16 文本推理**

[返回系统升级方案](FLEXENGINE_HYBRID_SERVING_PLAN_CN.md)　｜　[当前适配器](../src/flexengine/inference/models/qwen2.py)　｜　[当前 GPU 测试](../tests/gpu/test_qwen3.py)

## 1. 当前进度与投入顺序

**5090 验收已完成**　Qwen3.5-4B 和 Qwen3-8B 已接入，四项前置问题的修复与测试见第 4 节。下表保留选型依据。尚未执行长负载性能实验。

**只新增一个模型时，选 Qwen3.5-4B。** 它与已有 Qwen3-4B 的权重规模接近，同时与 Qwen3.5-9B 的缓存形状相同。只增加一套权重就能构成两组有意义的实验。先在 4B 上找出调度和显存问题，再把同一策略原样迁移到 9B。

| 优先级 | 增量工作 | 能回答的问题 | 完成条件 |
|---|---|---|---|
| P0 | 修复第 4 节的评测与资源回收问题 | 能否相信多模型结果，系统能否持续前进？ | 两个同规模模型产物分离，页满时仍有进展，启动路径和分块均有测试 |
| P1 | Qwen3.5-4B，沿用混合文本路径 | 同样的活跃状态与快照占用，较轻的模型在多大负载下还值得保存快照？ | 真实权重比对、分块、重放、取消与长负载均通过 |
| P1 | Qwen3-8B，沿用全注意力路径 | 当权重处于约 15–17 GiB 档时，高 KV 成本是否先于算力成为瓶颈？ | 已核对分片及版本并验证图回放，后续分开评估 eager 和图回放性能 |
| P1 辅助 | Qwen3.5-0.8B 和本地已有 Qwen3-0.6B | 分块、跨页、取消、重放能否在每次代码变更后快速验证？ | 日常用随机缩层模型，定期跑小模型真实权重。0.8B 不代表 9B 的状态布局 |
| P2 | [OLMo Hybrid 7B](https://huggingface.co/allenai/Olmo-Hybrid-7B) | 同样 24 层 Gated DeltaNet 和 8 层全注意力，KV 成本增至 3.75 倍后，策略能否迁移？ | 独立适配器，按模型原生规则处理位置编码、非方阵状态和负特征值；留作未参与调参的验证集 |
| P3 | [Nemotron Nano 9B v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2) | 用 Mamba-2 检验状态接口是否真正独立于 DeltaNet | 跑通独立的 Mamba-2 状态保存、恢复、卷积更新与重放；先验证原生加载器与官方许可条件 |

**暂缓项。** Qwen3.5-2B 与 0.8B 的缓存形状相同，可在需要小模型算力梯度时补上。Qwen3-14B 适合单请求极限测试，默认池和权重会挤压工作区。大 MoE 需要计算所有常驻专家的权重，不能按单 token 激活参数选卡。量化、CPU 卸载和多模型共驻会同时改变带宽、延迟与剩余显存，放到单模型基线稳定以后。

## 2. 把“能装下”拆成可核算的预算

下面的链接指向官方结构配置。用本地 Transformers 5.22.2 在 meta 设备构造对应的文本 CausalLM，对唯一参数计数后乘以 2 字节，已考虑词嵌入和输出头共享。表中不包含视觉塔、额外预测头及服务运行时的临时分配。模型品牌标注的 B 数不能直接用于精确估算。

**两档负载均为 8 个独立请求。** 第一档每请求总长 2,048，第二档输入 4,096、预留输出 128。假设无 KV 共享、无额外快照和图保留页。下表为权重、KV 池和活动状态三项之和，单位 GiB。每个模型独立运行。**不是实测显存峰值或可用并发承诺。**

| 模型与官方配置 | 权重 GiB | KV KiB/token | 私有状态 MiB/请求 | 8 × 2,048 | 8 × 4,224 |
|---|---:|---:|---:|---:|---:|
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) | 1.11 | 112 | — | 2.86 | 4.72 |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/config.json) | 1.40 | 12 | 18.84 | 1.74 | 1.94 |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) | 3.51 | 12 | 18.84 | 3.84 | 4.04 |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json) | 7.49 | 144 | — | 9.74 | 12.13 |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json) | 7.83 | 32 | 49.50 | 8.72 | 9.25 |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) | 15.26 | 144 | — | 17.51 | 19.90 |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) | 16.68 | 32 | 49.50 | 17.56 | 18.10 |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/blob/main/config.json) | 27.51 | 160 | — | 30.01 | 32.66 |
| [Olmo-Hybrid-7B](https://huggingface.co/allenai/Olmo-Hybrid-7B/blob/main/config.json) | 13.84 | 120 | 52.73 | 16.13 | 18.12 |
| [Nemotron Nano 9B v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/blob/main/config.json) | 16.56 | 16 | 137.53 | 17.88 | 18.15 |

- **KV** 每 token 字节数为 `全注意力层数 × 2 × KV 头数 × 头维度 × 2 字节`。页容量为 16 token。当前 [分配器](../src/flexengine/engine/kv_cache/allocator.py) 一次性创建 K/V 张量，应按已配置的页池计算，即使只提交一个短请求。
- **状态** 假设递归张量 FP32、卷积缓冲 BF16 保留四个位置。Qwen3.5-4B/9B 每线性层的两项分别为 `32 × 128 × 128 × 4` 和 `8192 × 4 × 2` 字节。乘 24 层为 49.5 MiB。OLMo 按 30 个 96 × 192 状态头计算，Nemotron 按 27 个 Mamba 块、128 个 80 × 128 状态头计算。后两者尚未实测，若后端使用 BF16 递归或不同的卷积缓冲区，必须重算。
- **可用预算** 按此前设备读数 31.84 GiB，首轮假设为 CUDA 上下文、激活、临时张量、其他占用与安全余量合计预留 4 GiB，约剩 27.84 GiB。实际以空闲显存、预热与最大批次的测量替代。不要对同一底层存储重复加总 allocated 和 reserved。
- **快照成本** 64 份额外的 49.5 MiB 状态副本就要约 3.09 GiB，尚未计算被固定的额外 KV 页。状态池、KV 页池的空闲空间不可默认互换。当前混合路径没有可用的前缀快照功能，相关预算为设计模拟。
- **边界** 14B 的 27.51 GiB 权重加默认 16,384 token KV 池约为 30.01 GiB。留给其他分配的空间约 1.84 GiB。即使缩池后能单条生成，也不宜用它做首轮在线服务主模型。

### 2.1 三个值得跑的反直觉实验

1. **短请求的混合缓存未必更小。** 同一个请求按实际已占页计算，Qwen3-4B 为 144 KiB/token，Qwen3.5-4B 为 32 KiB/token 外加 49.5 MiB。忽略权重与整池预分配，两者相交于约 453 token。按 16-token 页向上取整，448 token 时前者更小，449 token 开始后者更小。测 128、448、449、512、2,048 和 4,096。分别画逻辑占用、实际池分配与延迟，不能据此推断 449 token 后一定更快。
2. **同形状不等于同收益。** 在 4B 与 9B 上固定 2,112 页、8 个活动槽、相同快照上限，测“跳过的 prefill 毫秒减去快照保存、恢复与切块毫秒”。再按各自剩余显存单独调池，分开报告固定预算与整卡容量。4B 省下的约 8.84 GiB 可以用于更大的状态池，也可以留给长输入工作区。
3. **用跨架构模型检验启发式。** 一份 49.5 MiB 的 Qwen3.5 快照相当于 1,584 token 的 KV；一份约 52.73 MiB 的 OLMo 快照约等于 450 token 的 KV。它们是字节等价点，不是最佳保存间隔。比较固定 token 间隔、按字节归一化的间隔、实测净收益准入三种策略，在每个模型内部进行消融。

## 3. 接入边界和本次验证

**2026-12-28，单张 RTX 5090**　Python 3.12.16、PyTorch 2.14.1+cu130、Transformers 5.19.0。使用[固定版本](../src/flexengine/inference/models/revisions.py)，一次加载一个模型。正式测试采用 BF16、Triton 注意力、128 个 16-token 页，单次预填充上限 4 token。与 Transformers 对照的是同一提示词最后一个位置的 logits。显存列为每个独立测试期间的 PyTorch 分配峰值，包含参考前向，不能代替长上下文服务的容量测量。

| 模型 | logits 余弦相似度 | 首步 top-1 | 峰值 MiB | API 续写开头 |
|---|---:|---|---:|---|
| Qwen3-4B | 0.999792 | 一致 | 8,544 | Paris |
| Qwen3.5-4B | 0.999963 | 一致 | 8,831 | Paris |
| Qwen3-8B | 0.999976 | 一致 | 16,475 | Paris |
| Qwen3.5-9B | 0.999978 | 一致 | 17,791 | Paris |

- [真实权重测试](../tests/gpu/test_qwen3.py) 覆盖两个请求交错预填充、取消其中一个、另一个跨页、回收状态和短文本生成。Qwen3 另测 CUDA Graph 回放和小池驱逐。该轮混合模型测试只运行文本，关闭前缀复用、图回放和 Triton RMSNorm。3.1 起支持配对快照的前缀复用。本机缺少可选线性算子，Gated DeltaNet 使用 PyTorch 参考实现。
- 单个 pytest 进程曾在连续加载模型时耗尽显存。为每个模型测试隔离生命周期，清理循环引用和空闲 CUDA 缓存后，全套 **129 项通过，2 条 SWIG 弃用警告**。不代表可以同时驻留全部权重。
- 真实 HTTP/SSE 在 127.0.0.1:8080 验证。正式入口覆盖 4 个模型，预热入口覆盖新增 2 个模型，每组并发 2，计量 2 次，每个预热组另发 1 次预热。12 个计量请求均为 HTTP 200 且有非空文本。重复执行时准确跳过 4 个正式组和 2 个预热组。此次仅验证运行流程，不构成吞吐或延迟结论。

**在已缓存模型的服务器上复跑**　服务由实验脚本临时启动和回收。以下评测复用验收目录，已完整的结果按指纹跳过；要另测，换新的 output 目录。

```bash
cd /workspace/FlexEngine
source .venv/bin/activate
export HF_HUB_OFFLINE=1
FLEX_RUN_REAL_MODEL_TESTS=1 FLEX_RUN_QWEN3_TESTS=1 python -m pytest -q -s --tb=short
export FLEX_BENCH_PORT=8080 FLEX_DTYPE=bfloat16
out=results/5090-acceptance
flexengine-run-proposal --matrix "$out/formal.json" --output "$out/formal" --repetitions 1 --requests 2 --max-output-tokens 8
flexengine-run-warm-benchmarks --matrix "$out/warm.json" --output "$out/warm"
```

### 3.1 选型阶段的辅助验证

- **本次真实 CPU 权重检查** 用本地缓存的 Qwen3-0.6B（revision `c1899de289a04d12100db370d81485cdf75e47ca`），FP32、materialized、4 token/页，18 个 token 按 7+10+1 切分。末位 logits 与一次性参考前向的余弦相似度约 0.99999982，最大绝对差约 1.69e−5，top-1 相同，释放后已用页为零。这仅验证单条数值路径，不评价回答质量。
- **本次结构验证** 用 PyTorch 2.15.0、Transformers 5.22.2、CPU BF16 和随机权重，保留原始每层维度，只取前 4 层并缩小词表至 512。Qwen3.5-0.8B、4B、9B 和 Qwen3-8B 分别交错两个 17-token 请求，切成 9+7+1，中间交换顺序，比较末位 logits。8 个样例 top-1 一致，最低余弦相似度约 0.999876。CPU 参考实现观测到 4B/9B 每层递归状态为 FP32 [1,32,128,128]，卷积为 BF16 [1,8192,4]。0.8B 分别为 [1,16,128,128] 和 [1,6144,4]。更换融合后端后需要重新测量。
- **未覆盖范围** OLMo 与 Nemotron 只核对结构及 meta 参数量，不能直接用当前适配器运行。Qwen3.5-0.8B 尚未在该 5090 上跑完整权重。

### 3.2 每个模型的准入清单

1. 固定权重、分词器和模板版本，核对输出头绑定、特殊 token 和 EOS 列表。按模型能力拒绝不支持的启动参数，在申请大块 GPU 显存之前返回错误。对未知架构不默认执行远程代码。
2. 用同一模型的参考实现，在第 1、15、16、17、127、128、129 个 token 与多段解码检查 logits。按真实序列确认分块发生；选用多条中文、英文和代码提示，避免以是否输出某个城市名作为唯一通过条件。
3. 覆盖请求换序、跨页、断连、重入与抢占。检查重放期间不重复发 token、不推进 RNG，释放后引用计数与占用恢复基线。
4. 依次完成短请求、最大输入、混合批和连续运行压力测试。报告预填充与解码峰值、GPU 空闲余量、首字延迟、P99 流式间隔、每秒达标请求数、拒绝和失败比例。

## 4. 已修复的问题与回归覆盖

| 原问题 | 实现与验证 |
|---|---|
| 正式和预热路径缺少启动超时 | [实验入口](../src/flexengine/research/experiments/runner.py) 复用同一个服务管理器，等待上限 300 秒，支持 FLEX_BENCH_PORT，健康检查、服务端与客户端对齐。启动超时测试断言清理子进程 |
| 两个 4B 模型实验同名 | [矩阵](../src/flexengine/research/experiments/matrix.py) 使用模型短名并拒绝重复配置名。结果目录增加版本、配置与轨迹指纹。续跑需匹配完成标记、计量数和客户端产物，历史目录不覆盖 |
| 空闲前缀占满页池后新请求停滞 | [引擎](../src/flexengine/engine/runtime.py) 在抢占前按 LRU 回收空闲缓存引用，以实际空闲页数决定停止。CPU 测试覆盖共享引用，4B 和 8B 的 4 页小池按 8、8、4 token 连续提交请求均成功 |
| 只有 adaptive 限制单请求分块 | [调度器](../src/flexengine/engine/scheduler/policies.py) 四种策略均按剩余预算、单请求上限和剩余输入的最小值分块。fcfs 真实权重测试核对 4、8、12、16 和跨页进度。相同参数下 adaptive 与 decode_first 目前排序相同 |

建议在上述回归之后增加模型能力清单与启动前容量校验。清单记录架构、每层类型、状态布局、可用后端、前缀与图回放能力、实测版本及测试级别。状态接口只暴露申请、估算、克隆、恢复、释放和字节统计，保留各模型的原生计算语义。OLMo 的配置中 rope_theta 为空，不能套用 Qwen 默认 10000 的回退逻辑。

## 5. 第一轮 5090 实验窗口

**起步设置。** 一次一个模型。8 个 4,096+128 的独立请求需要 8 × 264 = 2,112 页，默认 1,024 页无法同时容纳。若以 4,608 作为每请求上线长度，8 路完全覆盖需 2,304 页；图暂存、被固定的前缀另算。下面是后续服务核验命令，使用 2,304 页，关闭前缀和图，避免两组能力不同。运行前确定权重 revision 和实际空闲显存。

```bash
source .venv/bin/activate
FLEX_DTYPE=bfloat16 flexengine serve --model Qwen/Qwen3.5-4B \
  --host 127.0.0.1 --port 8080 --attention triton \
  --max-model-len 4608 --max-num-seqs 8 --num-blocks 2304 --block-size 16 \
  --policy adaptive --token-budget 256 --prefill-chunk-size 128 \
  --no-prefix-cache --no-cuda-graph
```

**最小筛选矩阵。** Qwen3-4B、Qwen3.5-4B、Qwen3-8B、Qwen3.5-9B，分别测试输入 128、512、4,096，输出上限 128，并发 1、4、8，每项 3 个配对种子，共 108 个短跑。先测 4B 两组，校验无误后再做 8B 与 9B。统一同场景的到达顺序，按各自 tokenizer 核对真实长度；跨模型同时提供相同文本组与相同 token 数组，分开解释。闭环筛容量，开环测超时，短跑不下 P99 结论。

**进入下一阶段的判断。** 若 9B 主要耗时在逐请求线性算子，先测批量线性更新和后端回退；若大量等待源于空闲页不足，优先修回收和准入；若共享前缀重算时间明显高于复制与切块开销，再做快照。以同一模型内的开关消融解释收益，跨模型只检验趋势。首轮结束应能用具体请求时间线解释哪一种资源先耗尽。
