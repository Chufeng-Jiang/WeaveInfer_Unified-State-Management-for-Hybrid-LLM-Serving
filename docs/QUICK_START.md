# WeaveInfer 5.0 — Quick start

**English** · [简体中文](QUICK_START.zh-CN.md) · [Documentation](README.md) · [Docker](#docker) · [Export](#export-the-runtime-environment)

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

## Docker

From the repository root, use a Linux AMD64 Docker engine with NVIDIA GPU support and a driver compatible with CUDA 13.2. Stop any service already using port 18080. The [Dockerfile](../Dockerfile) installs Python 3.13, the [runtime pins](../data/environment/runtime/requirements.txt) and the project wheel. The [build context](../.dockerignore) excludes experiment records, virtual environments and model weights.

```bash
docker build -t weaveinfer:5.0 .
docker run --rm --gpus all weaveinfer:5.0 check-env
docker run --rm --name weaveinfer --gpus all \
  -p 127.0.0.1:18080:8000 \
  -v weaveinfer-hf:/home/weaveinfer/.cache/huggingface \
  weaveinfer:5.0
```

The image runs as UID 10001 and starts Qwen3.5-4B with Triton. The first run downloads the pinned weights into the named volume. The container listens on port 8000. Only the host loopback address is published. Use the same requests from step 3 after model loading, then run `docker stop weaveinfer`. Keep the volume to reuse the weights.

The manual [container smoke workflow](../.github/workflows/container.yml) builds the image and checks the CLI, CPU environment export and benchmark plan offline. It does not load a model or validate GPU serving.

## Export the runtime environment

Run in an installed environment. Each default export creates a timestamped folder under `results/environment/`. An explicit output folder must be new or empty. The CPU option skips GPU inspection. It does not enable CPU inference.

```bash
weaveinfer export-env
weaveinfer export-env --device cpu --output results/environment/cpu-check
```

- `requirements.txt` pins the installed dependencies of WeaveInfer and its Triton extra. It omits the project itself, editable URLs and unrelated development tools. Install the same checkout alongside the exported pins with `uv pip install -r <folder>/requirements.txt -e '.[triton]'`.
- `system.json` records Python, PyTorch, CUDA, GPU information when available, the project version and model revisions. Use `--python PATH` to inspect a different environment with WeaveInfer installed. `--flashinfer` adds that extra. `--no-triton` omits the explicit extra, though PyTorch can still require Triton.

### Optional engine snapshots

Provide only the interpreters you use. The example assumes both environments already exist. Each snapshot lists the packages installed in its own interpreter. Keep `requirements-vllm.txt` and `requirements-sglang.txt` separate from the serving environment.

```bash
weaveinfer export-env --output results/environment/comparison \
  --vllm-python .venv-vllm/bin/python \
  --sglang-python .venv-sglang/bin/python
```
