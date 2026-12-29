# Linux/amd64. PyTorch wheels supply CUDA user-space libraries.
# The host supplies the NVIDIA driver and GPU container runtime.
FROM python:3.13-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/weaveinfer/.cache/huggingface WEAVEINFER_DEVICE=cuda:0
WORKDIR /app
# Triton compiles host helpers at runtime.
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 weaveinfer \
    && mkdir -p "$HF_HOME" /app/results \
    && chown -R weaveinfer:weaveinfer /home/weaveinfer /app/results
COPY data/environment/runtime/requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY benchmarks/configs/phase1.json ./benchmarks/configs/
RUN python -m pip install --no-cache-dir --no-deps '.[triton]' && python -m pip check
USER weaveinfer
RUN weaveinfer --help && weaveinfer serve --help
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10m --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/readyz', timeout=3).close()"]
ENTRYPOINT ["weaveinfer"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000", "--model", "Qwen/Qwen3.5-4B", "--attention", "triton", "--policy", "auto", "--prefix-cache", "--checkpoint-policy", "adaptive", "--checkpoint-interval", "64", "--max-num-seqs", "2", "--hybrid-state-slots", "2", "--num-blocks", "256", "--max-model-len", "2048", "--prefill-chunk-size", "256", "--token-budget", "512"]
