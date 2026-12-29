# WeaveInfer 5.0 — 接口与限制

[English](LIMITATIONS.md) · **简体中文** · [文档目录](README.zh-CN.md)

## 部署范围

一个服务进程加载一个模型，由一个 GPU 工作线程执行推理。内置 HTTP 服务没有身份验证和 TLS。建议仅监听本机，或在服务前部署带身份验证的代理。[快速开始](QUICK_START.zh-CN.md)使用本地客户端。

## 请求格式

[POST /v1/completions](../src/serving/api/server.py) 接受一个字符串 `prompt`，每次返回一个候选结果。设置 `stream` 为 `true` 可启用 SSE。接口不支持聊天消息、图像、提示词数组或未声明的字段。

| 可选字段 | 取值 |
| --- | --- |
| `model` | 当前已加载的模型 ID |
| `max_tokens` | 正整数，受输出长度和上下文上限约束 |
| `temperature`、`top_k` | 温度范围为 0 到 5，top-k 为非负整数 |
| `priority`、`seed` | 优先级为 −10 到 10 的整数，随机种子为非负整数 |

使用 `DELETE /v1/requests/{request_id}` 取消活跃请求。未知或已结束的请求返回 404。等待队列已满时返回 429，并携带 `Retry-After: 1`。工作线程异常退出时，先检查 `GET /healthz` 和服务日志，再重启。服务不可用期间，就绪检查返回 503。

## 显存与执行条件

- [KV 缓存](../src/memory/allocator.py)和[混合状态池](../src/memory/hybrid.py)分别分配容量。请求迟迟未获准入时，同时检查空闲 KV 块和状态槽。CPU 只接收线性层的冷快照，KV 页仍占用显存。
- [拼接预填充](../src/execution/capabilities.py)要求兼容的 Qwen3.5 层、CUDA、Triton 注意力、批量解码、混合算子和池化状态。引擎逐批判断资格。具体行顺序和 token 限制见[执行能力与数据所有权](ARCHITECTURE.zh-CN.md#执行能力与数据所有权)。
- CUDA Graph 仅在符合条件的解码批次上回放。启用开关后，可通过[单步追踪](PROFILING.zh-CN.md)确认实际执行情况。
- 模型支持范围见[适配器注册表](../src/models/registry.py)和[固定模型版本](../src/models/revisions.py)。更换权重版本后，先验证兼容性再比较性能。

## 已知数值偏差

在 RTX 3080 Ti Laptop 上，Qwen3.5-4B 混合解码测试中有一行的槽位算子输出与原生路径的余弦相似度为 0.964159，低于串行对照的 0.978629。提交 `62c243a` 和本次更新均复现了该偏差。详见[测试记录](../TEST_RESULTS.txt)。
