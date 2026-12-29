# WeaveInfer 5.0 — 文档目录

[English](README.md) · **简体中文**

[项目首页](../README.zh-CN.md) · [English overview](../README.md)

WeaveInfer 在单张 GPU 上部署一个模型。第一次使用时，先启动本地服务，再沿请求路径了解调度、状态管理和执行过程。

| 目标 | 指南 |
| --- | --- |
| 构建镜像或导出服务依赖 | [Docker](QUICK_START.zh-CN.md#docker) · [环境导出](QUICK_START.zh-CN.md#导出运行环境) |
| 启动 Qwen3.5-4B，发送流式补全请求 | [快速开始](QUICK_START.zh-CN.md) |
| 理解前缀复用、调度决策与故障恢复 | [引擎架构](ARCHITECTURE.zh-CN.md) |
| 核对接口字段、容量限制与算子回退条件 | [接口与限制](LIMITATIONS.zh-CN.md) |
| 分析单步耗时和 GPU 算子 | [性能分析](PROFILING.zh-CN.md) |

![共享 KV 页、独立状态槽与下一步批次调度](figures/hybrid-serving.zh-CN.svg)

性能测量见[基准测试指南](../benchmarks/configs/README.md)。[实验报告](experiments/README.zh-CN.md)按实际测试版本列出结果。
