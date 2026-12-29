# Experiment records / 实验原始记录

[English report](../docs/experiments/README.md) · [中文报告](../docs/experiments/README.zh-CN.md) · [File manifest / 文件清单](manifest.csv) · [Size exclusions / 超限文件](oversize.csv)

This snapshot contains 6,048 files from the local `results/` and `logs/` directories. It includes exploratory, failed and partial runs. Use the reports above to identify the runs used in published comparisons. Historical engine names and versions are preserved. New runs write outside this snapshot.

本归档保留了本地实验的原始目录结构，包含探索、失败和未完成的运行。正式对照组以中英文报告为准。历史引擎名和版本号保持原样，后续运行不会写入本目录。

| Records / 记录 | Location / 目录 |
| --- | --- |
| Cross-engine serving / 跨引擎服务测试 | [Phase 1](results/phase1/), [matrix](results/all5090/benchmark_matrix.csv) |
| Decode and capacity / 解码与吞吐 | [4.2](results/rtx5090-42/) |
| Mixed batches / 混合批次 | [4.0](results/formal40/), [4.1](results/formal41/), [4.1 guarded](results/guarded41/) |
| Regression and packaging / 回归与打包 | [5.0](results/refactor5/), [logs](logs/) |
| GPU profiling / GPU 性能分析 | [Existing tracked files / 已有文件](../docs/experiments/archive/profiling) |

The manifest records the size and SHA-256 of each archived file after replacing local home paths in 47 files. Six step traces above 100 MiB are listed separately. The archive excludes source snapshots, scripts, patches, build packages and virtual environments.

清单中的大小和 SHA-256 对应归档副本，其中 47 个文件已隐藏本机用户目录。6 个超过 100 MiB 的逐步跟踪文件单独列出。归档不包含源码快照、脚本、补丁、安装包和虚拟环境。
