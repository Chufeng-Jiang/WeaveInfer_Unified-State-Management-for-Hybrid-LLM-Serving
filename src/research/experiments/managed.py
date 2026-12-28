"""Launch isolated comparison servers on a free loopback port, one per GPU."""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from weaveinfer import __version__
from weaveinfer.models.revisions import MODEL_REVISIONS


def command(case, *, python, port, log_dir, blocks, cold_slots=4, compression="fp32", model_path=None,
            checkpoint_slots=4, fixed=False, profile=False, tokenizer_path=None):
    """Keep the requested revision and batch limit fixed across servers."""
    model = case.model
    engine = case.engine
    if tokenizer_path is not None and engine != "sglang":
        raise ValueError("tokenizer override requires SGLang")
    hybrid = "Qwen3-" not in model
    concurrency = case.concurrency
    length = case.input_length + case.output_length
    revision = MODEL_REVISIONS[model]
    address = ["--host", "127.0.0.1", "--port", str(port)]
    base = [str(python), "-m"]
    if engine == "weaveinfer":
        # Reserve the pinned dense graph scratch pages separately.
        if not hybrid:
            from weaveinfer.execution.graphs.cuda_graph import DecodeGraphManager
            blocks += max(DecodeGraphManager("cuda:0").buckets)
        cmd = [*base, "weaveinfer.serving.cli.server", *address, "--model", model, "--model-revision", revision,
               "--attention", "triton", "--policy", "auto",
               "--max-num-seqs", str(concurrency), "--hybrid-state-slots", str(concurrency),
               "--max-model-len", str(length), "--token-budget", "512", "--prefill-chunk-size", "256",
               "--block-size", "16", "--num-blocks", str(blocks), "--prefix-cache",
               "--checkpoint-policy", "fixed" if fixed else "adaptive", "--checkpoint-interval", "64",
               "--checkpoint-slots", str(checkpoint_slots),
               "--cuda-graph", "--trace-dir", str(log_dir / "trace")]
        cmd.extend(["--cost-microbench", "--selective-lm-head"])
        if profile:
            cmd.append("--profile-kernels")
        if hybrid:
            if "Qwen3.5" in model:
                cmd.append("--packed-prefill")
            cmd.extend(["--hybrid-kernels", "--cold-slots", str(cold_slots), "--cold-dtype", compression])
        return cmd
    location = str(model_path or model)
    extra = [] if model_path else ["--revision", revision]
    common = [*address, "--served-model-name", model, "--dtype", "bfloat16", *extra]
    if engine == "vllm":
        cmd = [*base, "vllm.entrypoints.openai.api_server", "--model", location, *common,
               "--max-model-len", str(length), "--max-num-seqs", str(concurrency),
               "--max-num-batched-tokens", "512", "--enable-prefix-caching",
               "--max-cudagraph-capture-size", str(concurrency), "--gpu-memory-utilization", "0.80"]
        if case.pressure != "low":
            from weaveinfer.research.benchmark.production_workload import LAYOUT

            # vLLM sizes its own hybrid pages. This is a target byte budget,
            # not a guarantee about the number of pages built by the engine.
            _, kv_kib, state_mib = LAYOUT[model]
            budget = blocks * 16 * kv_kib * 1024 + int((concurrency + checkpoint_slots) * state_mib * 2**20)
            cmd += ["--kv-cache-memory-bytes", str(budget)]
        if "Qwen3.5" in model:
            cmd += ["--language-model-only"]
        if hybrid:
            cmd += ["--mamba-ssm-cache-dtype", "float32"]
        return cmd
    if engine == "sglang":
        cmd = [*base, "sglang.launch_server", "--model-path", location, *common, "--context-length", str(length),
               "--max-running-requests", str(concurrency), "--mem-fraction-static", "0.80",
               "--chunked-prefill-size", "512", "--cuda-graph-max-bs-decode", str(concurrency),
               "--attention-backend", "triton", "--disable-prefill-cuda-graph"]
        if tokenizer_path is not None:
            cmd.extend(["--tokenizer-path", str(Path(tokenizer_path).absolute())])
        if case.pressure != "low":
            cmd += ["--max-total-tokens", str(blocks * 16)]
        if "Qwen3.5" in model:
            cmd += ["--language-only"]
        if hybrid:
            cmd += ["--mamba-ssm-dtype", "float32"]
        return cmd
    raise ValueError(f"Unrecognized engine {engine}")


def _stop(process):
    # Only the private POSIX process group created by this context.
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            pass
    for sig, wait in ((signal.SIGTERM, 4), (signal.SIGKILL, 3)):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        end = time.monotonic() + wait
        while time.monotonic() < end:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
    process.wait(timeout=5)


@contextmanager
def server(case, log_dir, blocks, *, port=8080, startup_timeout=480, external=None,
           cold_slots=4, compression="fp32", model_path=None, checkpoint_slots=4, fixed=False, profile=False,
           tokenizer_path=None, source=None, source_version=None):
    if not 1 <= port <= 65535:
        raise ValueError("invalid port")
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
        probe.listen(1)
    engine = case.engine
    env = {k: v for k, v in os.environ.items() if not k.startswith("WEAVEINFER_") and k != "PYTHONPATH"}
    env.update(OMP_NUM_THREADS="4", TOKENIZERS_PARALLELISM="false",
               VLLM_NO_USAGE_STATS="1", DO_NOT_TRACK="1")
    python = sys.executable
    if engine == "weaveinfer":
        if model_path:
            env["HF_HUB_CACHE"] = str(Path(model_path).resolve().parents[2])
        package = Path(__file__).resolve().parents[2]
        src = package.parent if package.name == "weaveinfer" else package
        expected = __version__
        if source is not None:
            src = Path(source).resolve() / "src"
            if not source_version:
                raise ValueError("explicit source requires an expected source version")
            if not (src / "weaveinfer.py").is_file():
                raise ValueError("Explicit source requires a WeaveInfer checkout with src/weaveinfer.py")
            expected = source_version
            init = src / "__init__.py"
            if f'__version__ = "{expected}"' not in init.read_text():
                raise ValueError(f"Incorrect source version for {engine}")
        env.update(PYTHONPATH=str(src), WEAVEINFER_DTYPE="bfloat16")
    elif external:
        python = str(Path(external).absolute())
    else:
        raise ValueError(f"Provide a Python interpreter for {engine}")
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = command(case, python=python, port=port, log_dir=log_dir.absolute(), blocks=blocks,
                  cold_slots=cold_slots, compression=compression, model_path=model_path,
                  checkpoint_slots=checkpoint_slots, fixed=fixed, profile=profile,
                  tokenizer_path=tokenizer_path)
    metadata = {"command": cmd, "revision": MODEL_REVISIONS[case.model], "engine": engine,
                "source": env.get("PYTHONPATH"), "start": time.time()}
    if engine in ("vllm", "sglang"):
        metadata["version"] = subprocess.check_output(
            [python, "-c", f"from importlib.metadata import version; print(version('{engine}'))"],
            env=env, text=True).strip()
    else:
        metadata["version"] = expected
    path = log_dir / "server.json"
    path.write_text(json.dumps(metadata, indent=2))
    url = f"http://127.0.0.1:{port}"
    with (log_dir / "server.log").open("x") as log, httpx.Client(trust_env=False) as client:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            deadline = time.monotonic() + startup_timeout
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited with {process.returncode}, see {log_dir}/server.log")
                try:
                    endpoint = "/healthz" if engine == "weaveinfer" else "/v1/models"
                    response = client.get(url + endpoint, timeout=2)
                    if response.status_code == 200:
                        data = response.json()
                        if engine != "weaveinfer" and case.model not in {m["id"] for m in data["data"]}:
                            raise RuntimeError("server model mismatch")
                        if engine == "weaveinfer":
                            spec = client.get(url + "/openapi.json", timeout=5).raise_for_status().json()
                            ready = client.get(url + "/readyz", timeout=5).raise_for_status().json()
                            if spec["info"]["version"] != expected or ready["model"] != case.model:
                                raise RuntimeError("server version or model mismatch")
                        metadata["startup_seconds"] = time.time() - metadata["start"]
                        metadata["health"] = data
                        path.write_text(json.dumps(metadata, indent=2))
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Server timed out, see {log_dir}/server.log")
            yield url
            if process.poll() is not None:
                raise RuntimeError("server stopped during the run")
            if engine == "weaveinfer":
                health = client.get(url + "/healthz", timeout=10).raise_for_status().json()
                (log_dir / "health.json").write_text(json.dumps(health, indent=2))
                if health["fault"] or health["running"] or health["waiting"]:
                    raise RuntimeError("server did not drain")
        finally:
            _stop(process)
