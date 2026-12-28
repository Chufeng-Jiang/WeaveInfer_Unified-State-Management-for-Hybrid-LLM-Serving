# WeaveInfer 5.0 快速开始

[历次实验和版本结论](experiments/README.zh-CN.md) · [English](experiments/README.md)

## 环境

在 Linux 或 WSL2 下从仓库根目录执行。先为当前 GPU 安装兼容的 CUDA 版 PyTorch。Python 版本需至少 3.10。

```bash
nvidia-smi
python -m pip install -e '.[dev,triton]'
weaveinfer check-env
```

由 4.x 升级时重新执行安装命令，以更新包映射和 CLI。源码现在直接位于 `src/core/`、`src/engine/` 等目录。仅使用[当前模块路径](ARCHITECTURE.md)。默认模型和实验使用[固定修订号](../src/models/revisions.py)，首次运行需要相应的 Hugging Face 权重或可用的本地缓存。

## 启动服务

```bash
weaveinfer serve --host 127.0.0.1 --port 8080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 4 --hybrid-state-slots 4 \
  --prefill-chunk-size 256 --token-budget 512 --trace-dir results/quickstart
```

在另一个终端检查就绪状态并提交流式请求。

```bash
curl -fsS http://127.0.0.1:8080/readyz
curl -N http://127.0.0.1:8080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Explain a KV cache in one sentence.","temperature":0,"max_tokens":32,"stream":true}'
curl -fsS http://127.0.0.1:8080/healthz
```

等待队列满时返回 429。工作线程异常退出时，服务会通知已有请求并拒绝新请求，健康与就绪检查均返回 503。若健康信息出现 `trace_error`，已有追踪文件可能不完整，排查磁盘和写入权限后重启服务并换用新的追踪目录。

## 跑测试

```bash
ruff check src scripts tests
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 python -m pytest -q -m 'not gpu'
```

完整回归需独占一张容量足够的 GPU。先停止手动启动的服务，准备七款实验模型及 Qwen2.5 测试权重。按当前 PyTorch 与 CUDA 版本安装 FlashInfer，检查所有真实权重测试的通过和跳过计数。全量脚本显式传入测试文件，防止环境中的 pytest 自动发现规则漏掉部分用例。

```bash
python -m pip install -e '.[dev,triton,flashinfer]'
bash scripts/test_all.sh -q
```

## 跑基准

对正在运行的服务进行单次 HTTP 回放时使用 `weaveinfer benchmark replay --help`。在独立 GPU 上自动启动服务并进行矩阵测量时，先查看计划。下列命令不会加载模型。

```bash
weaveinfer benchmark run --config benchmarks/configs/phase1.json --dry-run
```

[单轮实验指南](../benchmarks/configs/README.md)说明如何开始、续跑、核验和生成报告。每次使用单独的运行目录。[4.2 的 RTX 5090 对照结果](experiments/archive/RTX5090_phase1/README.md)保留原始版本标识，5.0 的测试结果不能用来推断吞吐差异。
