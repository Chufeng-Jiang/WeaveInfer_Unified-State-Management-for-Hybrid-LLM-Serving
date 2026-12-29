# WeaveInfer 5.0 — 快速开始

[English](QUICK_START.md) · **简体中文** · [文档目录](README.zh-CN.md) · [Docker](#docker) · [导出环境](#导出运行环境)

以下命令在本机启动 **Qwen3.5-4B 文本补全服务**。需要 Linux x86_64 或 WSL2、Git、curl、uv 和支持 CUDA 13.2 的 NVIDIA 驱动。已在 16 GiB RTX 3080 Ti Laptop GPU 上验证。首次加载需要从 Hugging Face 下载指定版本的模型，已有缓存时可以直接使用。

[运行依赖](../data/environment/runtime/requirements.txt) · [已验证的软硬件环境](../data/environment/runtime/system.json)

## 1. 创建环境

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

## 2. 在第一个终端启动服务

确认 `weaveinfer check-env` 的 `gpu` 字段显示显卡名称。此配置允许两个并发请求，每个请求最多 2,048 个 token（含输入和输出）。请保持终端开启。

```bash
weaveinfer serve --host 127.0.0.1 --port 18080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 2 --hybrid-state-slots 2 \
  --num-blocks 256 --max-model-len 2048 --prefill-chunk-size 256 --token-budget 512
```

服务只监听本机，未启用身份验证。运行环境使用 Triton 注意力。未安装可选的 `causal-conv1d` 和 `flash-linear-attention` 时，部分混合算子会使用较慢的 PyTorch 实现。

## 3. 在第二个终端发送请求

模型加载完成后执行以下命令。第一条应返回 `"ready":true`，第二条会逐步输出文本。

```bash
curl -fsS http://127.0.0.1:18080/readyz
curl -fsSN http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-4B","prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

看到 `data: [DONE]` 表示请求结束。回到第一个终端按 **Ctrl+C** 停止服务并释放显存。下次启动只需在项目根目录执行 `source .venv/bin/activate`，再运行第 2 步。

## 服务检查

启动失败时先查看第一个终端的日志。确认 [模型版本](../src/models/revisions.py) 与本机缓存一致，并检查可用显存。保持端口与启动参数一致。

```bash
curl -fsS http://127.0.0.1:18080/healthz
curl -fsS http://127.0.0.1:18080/metrics
```

[接口与限制](LIMITATIONS.zh-CN.md) · [性能分析](PROFILING.zh-CN.md)

## Docker

从仓库根目录运行。需要支持 NVIDIA GPU 的 Linux AMD64 Docker 引擎，以及兼容 CUDA 13.2 的显卡驱动。先停止占用 18080 端口的服务。[Dockerfile](../Dockerfile) 使用 Python 3.13，安装[固定版本的运行依赖](../data/environment/runtime/requirements.txt)和项目安装包。[构建上下文](../.dockerignore)排除了实验记录、虚拟环境和模型权重。

```bash
docker build -t weaveinfer:5.0 .
docker run --rm --gpus all weaveinfer:5.0 check-env
docker run --rm --name weaveinfer --gpus all \
  -p 127.0.0.1:18080:8000 \
  -v weaveinfer-hf:/home/weaveinfer/.cache/huggingface \
  weaveinfer:5.0
```

镜像使用 UID 10001 运行，默认以 Triton 启动 Qwen3.5-4B。首次启动会把固定版本的权重下载到命名卷。容器内部监听 8000 端口，宿主机仅在本机回环地址开放 18080 端口。模型加载完成后，按第 3 步发送请求。用 `docker stop weaveinfer` 停止服务，保留命名卷即可复用权重。

手动触发的[容器检查工作流](../.github/workflows/container.yml)会构建镜像，并在断网环境检查命令行、CPU 环境导出和基准计划。该流程不加载模型，也不验证 GPU 推理。

## 导出运行环境

在已安装 WeaveInfer 的环境中执行。默认在 `results/environment/` 下按 UTC 时间新建目录。手动指定的输出目录必须为空或尚未创建。`--device cpu` 会跳过 GPU 信息采集，不会启用 CPU 推理。

```bash
weaveinfer export-env
weaveinfer export-env --device cpu --output results/environment/cpu-check
```

- `requirements.txt` 固定 WeaveInfer 和 Triton 扩展实际使用的依赖版本，排除项目自身、本机可编辑安装路径和无关开发工具。可在同一版本的源码目录中执行 `uv pip install -r <目录>/requirements.txt -e '.[triton]'` 安装。
- `system.json` 记录 Python、PyTorch、CUDA、可用的 GPU 信息、项目版本和模型修订号。用 `--python PATH` 指定另一个已经安装 WeaveInfer 的环境。用 `--flashinfer` 加入对应扩展。用 `--no-triton` 取消显式选择 Triton 扩展，PyTorch 本身仍可能依赖 Triton。

### 可选的对照引擎快照

只传入实际使用的解释器。以下示例假定两个环境均已创建。工具分别记录各自环境内安装的所有包。`requirements-vllm.txt` 和 `requirements-sglang.txt` 应分别保留，避免与主服务环境混装。

```bash
weaveinfer export-env --output results/environment/comparison \
  --vllm-python .venv-vllm/bin/python \
  --sglang-python .venv-sglang/bin/python
```
