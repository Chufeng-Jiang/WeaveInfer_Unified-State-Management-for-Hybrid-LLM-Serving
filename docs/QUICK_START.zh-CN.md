# WeaveInfer 5.0 — 快速开始

[English](QUICK_START.md) · **简体中文** · [文档目录](README.zh-CN.md)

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
