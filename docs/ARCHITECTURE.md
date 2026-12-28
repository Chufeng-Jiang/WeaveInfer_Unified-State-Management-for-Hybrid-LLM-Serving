# WeaveInfer 5.0 架构与迁移

一个服务进程加载一个模型。一个工作线程负责 GPU 上的推理。请求提交、调度、取消、状态提交和结束都通过同一把引擎锁串行化。HTTP 层负责连接与流式传输，推理层通过请求事件队列交付结果。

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

## 模块与职责

源码根目录为 `src/`。安装包名为 `weaveinfer-runtime`，Python 包名为 `weaveinfer`。[打包配置](../pyproject.toml)将包根直接映射到源码根目录。在源码环境执行 `PYTHONPATH=src python -m weaveinfer` 时，[入口文件](../src/weaveinfer.py)加载同一个包及命令分派器。

| 目录 | 职责 |
| --- | --- |
| [core](../src/core/) | 配置、请求状态机、批次特征和异常类型 |
| [engine](../src/engine/) | 线程和锁、请求队列、资源初始化、单步协调与结果发布 |
| [scheduler](../src/scheduler/) | 策略控制器、成本模型、动态分块、抢占和批次预留 |
| [memory](../src/memory/) | KV 页、引用计数、前缀索引、混合状态槽、冷热快照 |
| [execution](../src/execution/) | 能力判定、批次执行、CUDA Graph、采样及执行计数 |
| [models](../src/models/) | 固定模型修订、适配器注册、模型前向、投影与状态行映射 |
| [kernels](../src/kernels/) | Attention、DeltaNet、Mamba、归一化和状态拷贝 |
| [serving](../src/serving/) | HTTP 接口与 CLI |
| [observability](../src/observability/) | 请求与步骤追踪、环境信息、指标及 NVTX |
| [benchmarks](../src/benchmarks/) | 计划冻结、单轮采集、续跑、完整性核验及报告 |
| [research](../src/research/) | 工作负载、服务启动、多轮实验、版本对照与分析 |
| [operations](../src/operations/) | 工作目录与环境导出 |

## 请求的一生

1. [RequestManager](../src/engine/request_manager.py) 编码并检查容量，分配请求 ID 和独立随机数生成器。队列达到上限时拒绝新请求。当取消操作在一次前向期间到达时，引擎会登记等待者。在当前步骤释放状态锁后，工作线程等待取消操作完成，再进入下一步。
2. [Engine](../src/engine/runtime.py) 准入请求并尝试恢复匹配的前缀。全注意力模型共享不可变 KV 页。混合模型还需恢复对应的卷积和递归快照，每个活跃请求保有独立可写槽位。CPU 冷缓存只卸载线性状态，KV 页仍占显存。
3. 调度器结合令牌预算、可用页、解码时限和重算成本提出计划。[BatchPlanner](../src/scheduler/reservation.py) 预留实际需要的资源。截短和抢占会改变批次，执行器使用预留后的行顺序与长度。
4. [ModelExecutor](../src/execution/executor.py) 对符合条件的纯解码批次尝试回放图，其他情况调用模型的 `forward(chunks, cache, batch)`。执行结果与计划逐行对应。完成前向后，成本模型接收实测时间，引擎提交状态。
5. [OutputProcessor](../src/engine/output_processor.py) 处理重放、采样、文本增量及结束事件。中间预填充块和重算的已发布前缀不会重复采样。终态释放资源，向客户端发出完成或错误事件。

## 执行能力与数据所有权

[ExecutionCapabilities](../src/execution/capabilities.py) 从模型、硬件、算子后端和配置解析一次能力。调度器、成本模型和模型适配器消费相同的判定结果。

- 计划阶段仅在配置的最大上下文可覆盖时计入 packed 调度余量。执行阶段检查本批实际位置、序列顺序和新增 token 数。服务允许长上下文时，短批次仍可使用 packed 路径。
- Qwen3.5 packed 路径要求至少一行多 token，每步新增不超过 4,096，行结束位置不超过 2,048。分组模式还要求已初始化的单 token 解码行排在多 token 行之前。纯解码单独判断 CUDA Graph 资格。
- [ExecutionState](../src/execution/state.py) 持有每个引擎的能力、部分图资源和执行计数。不可变的 `BatchExecution` 为一次前向指定 `sampling_rows`。取值为 `None` 时投影全部行，空元组跳过所有行，非空元组仅投影指定行。KV 缓存只负责存储与寻址。
- 适配器按模型类型注册。Qwen2、Qwen3 和 Qwen3.5 共享 `QwenAdapter`。OLMo 和 Nemotron 使用各自的解码结构，共用槽位与输出约定。

## 故障与恢复

| 事件 | 引擎行为 |
| --- | --- |
| 等待队列满 | HTTP 429，已有请求继续 |
| 追踪文件写入失败 | 记录首个 `trace_error`，关闭后续写入，保留服务能力 |
| 混合推理在发布前发生符合恢复条件的 OOM | 逆序撤销预留，丢弃可能被改写的状态，每个受影响的请求最多重试一次 |
| 已开始发布后失败、不可恢复的执行错误或工作线程异常退出 | 停止接收新请求，通知运行和等待中的客户端，清理请求与缓存。健康与就绪接口返回 HTTP 503 |
| 主动停止 | 退出工作循环，取消剩余请求并释放资源 |

[故障回归测试](../tests/integration/test_worker_health.py) 覆盖追踪写入失败、线程退出和不可用时的 HTTP 行为。[执行状态测试](../tests/unit/test_execution_state.py) 覆盖能力、批次隔离和原生回退。

## 从 4.x 迁移

5.0 删除旧模块和转发别名。下表路径均省略 `weaveinfer.` 前缀。

| 原导入 | 当前导入 |
| --- | --- |
| `engine.config`、`engine.errors` | `core.config`、`core.errors` |
| `engine.scheduler.state`、`engine.execution.batch` | `core.request`、`core.batch` |
| `engine.kv_cache.*` | `memory.*` |
| `engine.scheduler.cost`、`engine.scheduler.cost_operators` | `scheduler.cost_model.model`、`scheduler.cost_model.operators` |
| `engine.reservation`、`engine.scheduler.policies` | `scheduler.reservation`、`scheduler.policies` |
| `engine.execution.cuda_graph`、`engine.sampling.sampler` | `execution.graphs.cuda_graph`、`execution.sampling.sampler` |
| `inference.models.qwen2.Qwen2Adapter` | `models.qwen.adapter.QwenAdapter` |
| `inference.models.registry`、`inference.attention.*` | `models.registry`、`kernels.attention.*` |
| `operations.observability.*` | `observability.*` |

外部适配器需要实现三参数前向方法并读取显式传入的批次信息。更名后，Python 包和命令行入口由 `flexengine` 改为 `weaveinfer`。构造引擎使用 `from weaveinfer.engine.runtime import Engine`。独立服务命令为 `weaveinfer serve`。HTTP 压测使用 `weaveinfer benchmark replay`，计划中的本项目引擎名统一为 `weaveinfer`。

历史报告保留当时的指标和版本号。重现历史程序请使用对应的 Git 快照。新实验按[基准指南](../benchmarks/configs/README.md)创建独立清单，保持同一轮的源码、权重和请求参数不变。
