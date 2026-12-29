# WeaveInfer 5.0 — Quick start

**English** · [简体中文](QUICK_START.zh-CN.md) · [Documentation](README.md)

Start a local **Qwen3.5-4B text completion server** with Linux x86_64 or WSL2, Git, curl, uv and an NVIDIA driver compatible with CUDA 13.2. This configuration was tested on a 16 GiB RTX 3080 Ti Laptop GPU. The first launch downloads the pinned model from Hugging Face unless it is already cached.

[Runtime requirements](../data/environment/runtime/requirements.txt) · [Tested environment](../data/environment/runtime/system.json)

## 1. Set up the environment

Skip the first two lines if you are already in the repository root. If needed, install uv with `python3 -m pip install --user uv` and ensure `~/.local/bin` is on your `PATH`.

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

## 2. Start the server in terminal 1

Confirm that `weaveinfer check-env` shows your GPU name in the `gpu` field. This configuration allows two concurrent requests with up to 2,048 tokens each, including input and output. Leave the terminal open.

```bash
weaveinfer serve --host 127.0.0.1 --port 18080 --model Qwen/Qwen3.5-4B \
  --attention triton --policy auto --prefix-cache --checkpoint-policy adaptive \
  --checkpoint-interval 64 --max-num-seqs 2 --hybrid-state-slots 2 \
  --num-blocks 256 --max-model-len 2048 --prefill-chunk-size 256 --token-budget 512
```

The server listens on localhost without authentication. It uses Triton attention. Without the optional `causal-conv1d` and `flash-linear-attention` packages, some hybrid operations fall back to slower PyTorch implementations.

## 3. Send a request from terminal 2

Wait for model loading to finish. The first command should return `"ready":true`. The second streams the completion.

```bash
curl -fsS http://127.0.0.1:18080/readyz
curl -fsSN http://127.0.0.1:18080/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3.5-4B","prompt":"The capital of France is","max_tokens":8,"temperature":0,"stream":true}'
```

The stream ends with `data: [DONE]`. Press **Ctrl+C** in terminal 1 to stop the server and release GPU memory. For later launches, run `source .venv/bin/activate` from the project root and repeat step 2.

## Service checks

If startup fails, inspect the first terminal, check the cached [model revision](../src/models/revisions.py) and confirm that the GPU has free memory. Use the same port as the server.

```bash
curl -fsS http://127.0.0.1:18080/healthz
curl -fsS http://127.0.0.1:18080/metrics
```

[API and limits](LIMITATIONS.md) · [Profiling](PROFILING.md)
