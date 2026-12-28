"""Replay one small, fixed trace on a fresh server for each model and policy.

This is a functional smoke test. The one-second offered window excludes drain.
SLOs are measured from scheduled arrival and use visible SSE gaps.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import httpx

from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.research.benchmark.runner import save_workload_trace
from weaveinfer.research.experiments.artifacts import ROOT, running_server

DENSE = ("Qwen/Qwen3-4B", "Qwen/Qwen3-8B")
MODELS = (*DENSE, "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B",
          "allenai/Olmo-Hybrid-7B", "nvidia/NVIDIA-Nemotron-Nano-9B-v2")
POLICIES = ("decode_first", "state_aware")
TRACE_ID = "cross-arch-transit-v1"
FIELDS = (
    "model", "policy", "status", "completed", "slo_pass", "short_pass", "long_pass",
    "arrival_goodput_rps", "e2e_ttft_p99_ms", "prefix_hits", "saved_tokens",
    "peak_active", "snapshots", "state_mib", "error",
)


def workload() -> list[dict]:
    """Two bursts of three arrivals compete for two active slots."""
    shared = (
        "Answer the passenger's question using the transit notice below. Give a short, direct answer. "
        "The Green Line train normally runs from Harbor Station to Central Library. "
        "This Saturday, maintenance will close the bridge between Park Avenue and Market Square. "
        "Free shuttle buses will connect those two stops every ten minutes from noon until six in the evening. "
        "No ticket is needed to board the shuttle.\n"
    )
    detail = (
        "Additional travel advice for passengers with a connection at Central Library follows. "
        "Please allow an extra fifteen minutes for the transfer at Park Avenue. "
        "The north entrance is closed for repairs, so use the south entrance beside the bakery. "
        "Staff wearing blue jackets can help passengers with luggage find the temporary bus stop. "
        "The first two seats on each bus are reserved for passengers who need assistance. "
        "For trips to the museum, take the Orange Line from Central Library and get off at Hill Street. "
        "The museum is a five minute walk from the station along the river.\n"
    )
    prompts = (
        (0, detail, "Which entrance is open?"),
        (1, "", "What day is the bridge closed?"),
        (2, detail, "What color jackets do staff wear?"),
        (500, "", "How often do buses arrive?"),
        (501, detail, "Which line serves Hill Street?"),
        (502, "", "How much does the shuttle cost?"),
    )
    return [
        {"serial": i, "request_id": f"transit-{i}", "seed": 42 + i, "arrival_offset_ns": ms * 1_000_000,
             "prompt": f"{shared}{extra}Question: {question}\nAnswer:", "max_output_tokens": 6,
             "slo_class": "long" if extra else "short"}
        for i, (ms, extra, question) in enumerate(prompts)
    ]


def _server_command(model, policy, port, traces):
    return [
        sys.executable, "-m", "weaveinfer.serving.cli.server", "--host", "127.0.0.1", "--port", str(port),
        "--model", model, "--model-revision", MODEL_REVISIONS[model], "--policy", policy,
        "--trace-dir", str(traces), "--prefix-cache", "--checkpoint-policy", "adaptive",
        "--checkpoint-interval", "32", "--prefill-chunk-size", "32", "--attention", "triton",
        "--no-cuda-graph", "--max-num-seqs", "2", "--token-budget", "64", "--block-size", "16",
        "--num-blocks", "256", "--hybrid-state-backend", "pool", "--hybrid-state-slots", "2",
    ]


def _client_command(model, base_url, trace, directory, count):
    return [
        sys.executable, "-m", "weaveinfer.research.benchmark.runner", "--url", f"{base_url}/v1/completions",
        "--model", model, "--mode", "trace", "--workload-trace", str(trace), "--trace-identity", TRACE_ID,
        "--requests", str(count), "--warmup-requests", "1", "--concurrency", str(count),
        "--max-output-tokens", "6", "--ttft-slo-ms", "2000", "--itl-slo-ms", "200",
        "--output", str(directory),
    ]


def _fetch(url: str, path: Path) -> httpx.Response:
    response = httpx.get(url, timeout=10)
    path.write_bytes(response.content)
    response.raise_for_status()
    return response


def _validate(row, summary, health, metrics, records, count):
    state = health.get("hybrid_state") or {}
    classes = summary["by_slo_class"]
    row.update(
        completed=summary["completed_requests"], slo_pass=summary["e2e_slo_pass_count"],
        short_pass=classes["short"]["e2e_slo_pass_count"], long_pass=classes["long"]["e2e_slo_pass_count"],
        arrival_goodput_rps=round(summary["arrival_goodput_requests_per_sec"], 3),
        e2e_ttft_p99_ms=round(summary["e2e_ttft_p99_ms"], 2) if summary["e2e_ttft_p99_ms"] is not None else None,
        prefix_hits=health["prefix_cache_hits"],
        saved_tokens=health["prefix_saved_tokens"], peak_active=state.get("peak_active"),
        snapshots=state.get("snapshots"), state_mib=round(state["reserved_bytes"] / 2**20, 2) if state else None,
    )
    if health["status"] != "ok" or health["fault"] or health["waiting"] or health["running"]:
        raise RuntimeError("unhealthy server or requests still in flight")
    totals = [float(line.split()[1]) for line in metrics.splitlines() if line.startswith("weaveinfer_requests_total ")]
    if totals != [count + 1]:
        raise RuntimeError("request metrics missing or inconsistent with workload")
    if (summary["failures"] or summary["offered_requests"] != count or row["completed"] != count
            or summary["status_counts"] != {"200": count}):
        raise RuntimeError("incomplete replay, see client_requests.jsonl")
    if (health["requests_total"] != count + 1 or health["requests_completed"] != count + 1
            or len(records) != count + 1 or any(
                r["error"] or r["finish_reason"] not in ("stop", "length") for r in records
            )):
        raise RuntimeError("failed warmup or mismatched server request trace")
    if row["model"] in DENSE:
        if state:
            raise RuntimeError("unexpected hybrid state for dense model")
    elif (state.get("backend") != "pool" or state["active"] or state["leases"] or state["pending"]
          or not 0 < state["peak_active"] <= 2 or state["reserved_bytes"] <= 0
          or state["snapshots"] + state["free"] != state["capacity"]
          or "weaveinfer_hybrid_state_slots{" not in metrics):
        raise RuntimeError("invalid hybrid state accounting, see health.json and metrics.prom")


def _run_pair(row, port, trace, directory, count):
    model, policy = row["model"], row["policy"]
    base = f"http://127.0.0.1:{port}"
    traces = directory / "engine-trace"
    server = _server_command(model, policy, port, traces)
    client = _client_command(model, base, trace, directory, count)
    env = {**os.environ, "WEAVEINFER_TRACE_IDENTITY": TRACE_ID, "WEAVEINFER_TTFT_SLO_MS": "2000", "WEAVEINFER_ITL_SLO_MS": "200"}
    with running_server(server, log_path=directory / "server.log", timeout=600,
                        health_url=f"{base}/healthz", env=env):
        ready = _fetch(f"{base}/readyz", directory / "ready.json").json()
        config = json.loads((traces / "run_metadata.json").read_text())["config"]
        if (not ready["ready"] or ready["model"] != model or config["model"] != model
                or config["model_revision"] != MODEL_REVISIONS[model] or config["scheduler_policy"] != policy):
            raise RuntimeError("model, revision or scheduler does not match requested configuration")
        with (directory / "client.log").open("w", encoding="utf8") as log:
            subprocess.run(client, check=True, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, timeout=660)
        health = _fetch(f"{base}/healthz", directory / "health.json").json()
        metrics = _fetch(f"{base}/metrics", directory / "metrics.prom").text
        summary = json.loads((directory / "summary.json").read_text())
        records = [json.loads(line) for line in (traces / "requests.jsonl").read_text().splitlines()]
        _validate(row, summary, health, metrics, records, count)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--output", type=Path, default=Path("results/cross-arch"))
    args = parser.parse_args(argv)
    root = args.output.resolve()
    if root.is_dir():
        root /= datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%S%fZ")
    root.mkdir(parents=True)
    print(f"Results: {root}", flush=True)
    trace = root / "workload.json"
    requests = workload()
    save_workload_trace(trace, TRACE_ID, requests, arrival_window_s=1.0)
    failures = 0
    with (root / "summary.csv").open("x", newline="", encoding="utf8") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        for model in dict.fromkeys(args.models):
            for policy in dict.fromkeys(args.policies):
                row = {"model": model, "policy": policy, "status": "ok"}
                directory = root / model.split("/")[-1] / policy
                directory.mkdir(parents=True)
                print(f"Starting {model} {policy}", flush=True)
                try:
                    _run_pair(row, args.port, trace, directory, len(requests))
                except Exception as exc:  # noqa: BLE001 - isolate failures to one model/policy pair
                    failures += 1
                    row.update(status="failed", error=f"{type(exc).__name__}: {exc}".splitlines()[0][:160])
                    (directory / "error.log").write_text(traceback.format_exc(), encoding="utf8")
                writer.writerow(row)
                output.flush()
                print(json.dumps(row), flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
