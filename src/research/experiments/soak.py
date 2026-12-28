"""Exercise a dedicated loopback WeaveInfer server, including real SSE disconnects."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path

import httpx

ENDPOINT = "/v1/completions"


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _prompts(cycle, concurrency):
    # Simple repeated words put the shorter fork around 128 tokens and
    # displace its checkpoint from a two-slot hot tier during the long pass.
    root = f"Travel log {cycle}. The route follows these directions:"
    common = root + " north" * 150
    prime = common + " north" * 172 + ". The last direction was"
    fork = common + " east. The last direction was"
    stream = common + " west. Continue the integer sequence to 500: 1, 2, 3, 4,"
    batch = []
    for i in range(concurrency):
        if i % 3 == 0:
            prompt = f"Record {cycle} / {i}. Count up from 1: 1, 2, 3,"
        elif i % 3 == 1:
            prompt = common + f" south. At stop {i} the direction changed to"
        else:
            prompt = root + " south" * 234 + f" east. Stop {i} is in the"
        batch.append(prompt)
    return prime, fork, stream, batch


async def _health(client):
    response = await client.get("/healthz")
    response.raise_for_status()
    health = response.json()
    _check(health["status"] == "ok" and not health.get("fault"), f"engine fault: {health.get('fault')}")
    return health


def _snapshot(health):
    state = health["hybrid_state"]
    _check(state and state["backend"] == "pool", "requires pooled hybrid state")
    checkpoints = health["checkpoints"] or {}
    cold = checkpoints.get("cold") or {}
    hot = checkpoints.get("hot_entries", 0)
    entries = checkpoints.get("entries", 0)
    used, retained = health["cache_used_blocks"], health["prefix_shared_blocks"]
    return {
        "submitted": health["requests_total"], "completed": health["requests_completed"],
        "cancelled": health.get("requests_cancelled"), "used_kv": used, "retained_kv": retained,
        "kv_capacity": used + health["cache_free_blocks"], "unaccounted_kv": used - retained,
        "slot_capacity": state["capacity"], "free_slots": state["free"], "hot": hot,
        "snapshots": state["snapshots"], "active": state["active"], "leases": state["leases"],
        "pending": state["pending"], "unaccounted_slots": state["capacity"] - state["free"] - hot,
        "aborts": state["aborts"], "duplicate_releases": state["duplicate_releases"],
        "prefix_hits": health["prefix_cache_hits"], "evictions": health["prefix_evictions"],
        "checkpoints": entries, "radix": checkpoints.get("radix"), "cold": cold or None,
    }


def _validate(row, initial):
    _check(row["submitted"] == row["completed"], "unfinished accepted requests")
    _check(not any(row[k] for k in ("active", "leases", "pending")), "live hybrid resources after drain")
    _check(row["unaccounted_kv"] == 0, "KV blocks retained outside cache")
    _check(row["unaccounted_slots"] == 0 and row["snapshots"] == row["hot"], "unaccounted state slots")
    cold = row["cold"]
    _check(row["checkpoints"] == row["hot"] + (cold["entries"] if cold else 0), "checkpoint count mismatch")
    if row["radix"] is not None:
        _check(row["radix"]["entries"] == row["checkpoints"], "radix count mismatch")
    if cold:
        _check(cold["entries"] + cold["free"] == cold["capacity"], "cold slot leak")
        _check(cold["used_bytes"] == cold["entries"] * cold["bytes_per_slot"], "cold bytes mismatch")
    for key in ("kv_capacity", "slot_capacity", "aborts", "duplicate_releases"):
        _check(row[key] == initial[key], f"unexpected change in {key}")


async def _drain(client, timeout):
    start = time.monotonic()
    while True:
        health = await _health(client)
        if not health["waiting"] and not health["running"] and not (health.get("hybrid_state") or {}).get("pending"):
            return _snapshot(health)
        if time.monotonic() - start >= timeout:
            raise TimeoutError("queue or state pool did not drain")
        await asyncio.sleep(0.02)


async def _complete(client, model, prompt, limit):
    response = await client.post(ENDPOINT, json={"model": model, "prompt": prompt, "temperature": 0,
                                                 "max_tokens": limit, "seed": 17})
    response.raise_for_status()
    body = response.json()
    usage = body["usage"]
    _check(body["model"] == model and body["choices"][0]["finish_reason"] in ("stop", "length"),
           "invalid completion")
    _check(0 < usage["completion_tokens"] <= limit and usage["prompt_tokens"] > 0, "invalid token counts")
    return {"id": body["id"], "input": usage["prompt_tokens"], "output": usage["completion_tokens"]}


async def _disconnect(client, model, prompt):
    payload = {"model": model, "prompt": prompt, "stream": True, "temperature": 0, "max_tokens": 128, "seed": 17}
    async with client.stream("POST", ENDPOINT, json=payload) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data:"):
                continue
            text = line[5:].strip()
            if text == "[DONE]":
                break
            part = json.loads(text)
            choice = part["choices"][0]
            if choice["finish_reason"] is not None:
                break
            if choice.get("text"):
                return {"id": part["id"], "disconnected": True}
    raise ValueError("stream ended before visible nonterminal text")


async def _burst(client, model, prompt, batch):
    async def submit(i):
        async with limit:
            if i == 0:
                return await _disconnect(client, model, prompt)
            return await _complete(client, model, batch[i - 1], 12)

    limit = asyncio.Semaphore(len(batch))
    tasks = [asyncio.create_task(submit(i)) for i in range(len(batch) + 1)]
    peak_waiting = peak_running = 0
    try:
        while True:
            _, pending = await asyncio.wait(tasks, timeout=0.03)
            if not pending:
                break
            health = await _health(client)
            peak_waiting = max(peak_waiting, health["waiting"])
            peak_running = max(peak_running, health["running"])
        return [t.result() for t in tasks], peak_waiting, peak_running
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def _cycle(client, model, cycle, concurrency, timeout):
    started = time.monotonic()
    invalid = {"prompt": "", "max_tokens": 1} if cycle % 2 else {"prompt": "bad", "max_tokens": 0}
    response = await client.post(ENDPOINT, json={"model": model, **invalid})
    _check(response.status_code == (400 if cycle % 2 else 422), "unexpected validation status")
    prime, fork, stream, batch = _prompts(cycle, concurrency)
    records = [await _complete(client, model, text, 2) for text in (prime, fork)]
    burst, waiting, running = await _burst(client, model, stream, batch)
    snapshot = await _drain(client, timeout)
    records.extend(burst)
    _check(len({r["id"] for r in records}) == len(records), "duplicate request ID")
    return {"cycle": cycle, "wall_s": time.monotonic() - started, "invalid_status": response.status_code,
            "requests": records, "peak_waiting_sampled": waiting, "peak_running_sampled": running,
            "drained": snapshot}


async def run(url, model, cycles, concurrency, output: Path, timeout=120, *, transport=None):
    address = httpx.URL(url)
    _check(address.scheme == "http" and address.host in ("127.0.0.1", "localhost", "::1")
           and not address.userinfo and address.path == "/" and not address.query and not address.fragment,
           "expected loopback HTTP base URL")
    _check(cycles > 0 and concurrency > 0 and math.isfinite(timeout) and timeout > 0, "invalid soak parameters")
    output.parent.mkdir(exist_ok=True, parents=True)
    report = {"status": "running", "url": url, "model": model, "requested_cycles": cycles,
              "concurrency": concurrency, "cycles": []}
    started = time.monotonic()
    with output.open("x", encoding="utf8") as stream:
        def save():
            report["wall_s"] = time.monotonic() - started
            stream.seek(0)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.truncate()
            stream.flush()

        try:
            async with httpx.AsyncClient(base_url=url, timeout=timeout, trust_env=False, transport=transport) as client:
                ready = await client.get("/readyz")
                ready.raise_for_status()
                _check(ready.json().get("ready") and ready.json()["model"] == model, "server model mismatch")
                initial = report["initial"] = await _drain(client, timeout)
                _validate(initial, initial)
                for i in range(1, cycles + 1):
                    result = await asyncio.wait_for(_cycle(client, model, i, concurrency, timeout), timeout)
                    report["cycles"].append(result)
                    row = result["drained"]
                    _validate(row, initial)
                    accepted = row["submitted"] - initial["submitted"]
                    _check(accepted == i * (concurrency + 3), "unexpected admissions or concurrent external traffic")
                    cancelled = None if initial["cancelled"] is None else row["cancelled"] - initial["cancelled"]
                    _check(cancelled is None or cancelled == i, "server did not confirm every stream cancellation")
                    report.update(accepted=accepted, completed=accepted - i, disconnected=i, cancelled=cancelled,
                                  rejected_invalid=i, prefix_hits=row["prefix_hits"] - initial["prefix_hits"],
                                  evictions=row["evictions"] - initial["evictions"])
                    if row["cold"]:
                        report["cold_delta"] = {k: row["cold"][k] - initial["cold"][k] for k in (
                            "offloads", "restores", "prefetches", "prefetch_hits", "prefetch_waits")}
                    save()
                report["status"] = "passed"
        except Exception as exc:
            report.update(status="failed", error=repr(exc))
            raise
        finally:
            save()
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120, help="seconds per cycle")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args(argv)
    result = asyncio.run(run(**vars(args)))
    print(json.dumps({k: v for k, v in result.items() if k not in ("initial", "cycles")}, indent=2))


if __name__ == "__main__":
    main()
