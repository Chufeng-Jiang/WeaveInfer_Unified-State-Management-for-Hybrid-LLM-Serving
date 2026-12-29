# WeaveInfer 5.0 — Documentation

**English** · [简体中文](README.zh-CN.md)

[Project overview](../README.md) · [中文项目介绍](../README.zh-CN.md)

WeaveInfer serves one model on one GPU. Start with the local server, then follow a request through scheduling, state management and execution.

| Goal | Guide |
| --- | --- |
| Build the image or export installed dependencies | [Docker](QUICK_START.md#docker) · [Environment export](QUICK_START.md#export-the-runtime-environment) |
| Start Qwen3.5-4B and stream a completion | [Quick start](QUICK_START.md) |
| Understand prefix reuse, scheduling and recovery | [Engine architecture](ARCHITECTURE.md) |
| Check API fields, capacity and fallback behavior | [API and limits](LIMITATIONS.md) |
| Inspect step traces and GPU kernels | [Profiling](PROFILING.md) |

![Shared KV pages, private state slots and the scheduler's next batch](figures/hybrid-serving.svg)

For measurements, see the [benchmark guide](../benchmarks/configs/README.md). The [experiment reports](experiments/README.md) label each result with the version measured.
