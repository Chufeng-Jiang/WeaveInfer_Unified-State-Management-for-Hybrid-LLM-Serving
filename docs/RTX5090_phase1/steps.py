"""Join each completed FlexEngine 4.2 run to per-case traces, skipping warmups.

Usage: python3 docs/RTX5090_phase1/steps.py results/phase1
GPU times are sums of CUDA-event durations. The phase prefix on a field
identifies a class of steps. For example, mixed_decode_tokens counts decode
inputs processed within mixed steps. The first output token follows prefill.
Average batch size counts actual requests, excluding graph padding.
"""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

KINDS = ("decode", "mixed", "prefill")
CUMULATIVE = ("packed_prefill_steps", "grouped_prefill_steps", "chunk_graph_replays")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def lines(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def check(ok, location):
    if not ok:
        raise ValueError(str(location))


def index_run(run):
    done = read(run / "done.json")
    server = read(run / "server/server.json")
    check(done["engine"] == server["engine"] == "flex4" and server["version"] == "4.2.0", run)
    cases, owners, expected = {}, {}, {}
    for path in sorted((run / "cases").glob("*/r1/summary.json")):
        summary = read(path)
        case = path.parent.parent.name
        check(
            case == summary["id"]
            and summary["model"] == done["model"]
            and summary["revision"] == server["revision"]
            and summary["engine"] == "flex4"
            and summary["completed"] == summary["requests"]
            and not summary["failures"],
            path,
        )
        cases[case] = (summary, Counter())
        for warmup, filename, count in [
            (True, "warmup.jsonl", summary["warmup"]),
            (False, "requests.jsonl", summary["requests"]),
        ]:
            client = list(lines(path.parent / filename))
            check(len(client) == count, path.parent / filename)
            for request in client:
                rid = request["server_request_id"]
                check(request["completed"] and rid and rid not in owners, (path, rid))
                owners[rid] = case, warmup
                if not warmup:
                    expected[rid] = request["input_tokens"], request["output_tokens"]
    check(len(cases) == done["completed"] > 0, run)
    found = set()
    for row in lines(run / "server/trace/requests.jsonl"):
        rid = row["request_id"]
        check(rid in owners and rid not in found and not row["error"] and row["state"] == "finished", (run, rid))
        found.add(rid)
        case, warmup = owners[rid]
        if warmup:
            continue
        summary, counts = cases[case]
        check(expected[rid] == (row["prompt_tokens"], row["output_tokens"]), (run, rid))
        counts.update(
            prompt_tokens=row["prompt_tokens"],
            output_tokens=row["output_tokens"],
            prefix_hits=int(row["prefix_cache_hit"]),
            effective_reused_tokens=row["effective_reused_tokens"],
            preemptions=row["preemptions"],
            replayed_tokens=row["replayed_tokens"],
        )
    check(found == owners.keys(), f"Missing server request in {run}")
    return cases, owners


def join_steps(run, cases, owners):
    seen, previous = set(), Counter()
    for i, step in enumerate(lines(run / "server/trace/steps.jsonl"), 1):
        ids = step["request_ids"]
        check(i == step["step"] and len(set(ids)) == len(ids) == step["batch_size"] > 0, (run, i))
        groups = {owners[k] for k in ids}
        check(len(groups) == 1, f"Step {i} crosses workloads or warmup in {run}")
        case, warmup = groups.pop()
        seen.update(ids)
        _, c = cases[case]
        # Snapshot counters span all cases and warmups within one launch.
        for field in CUMULATIVE:
            delta = step[field] - previous[field]
            check(delta >= 0, (run, field, i))
            previous[field] = step[field]
            if not warmup:
                c[field] += delta
        if warmup:
            c["excluded_warmup_steps"] += 1
            continue
        p, d, ms = step["prefill_tokens"], step["decode_tokens"], step["gpu_ms"]
        chunks = step["prefill_chunks"]
        check(
            p + d == step["new_tokens"] > 0
            and sum(chunks) == p
            and len(chunks) + d == len(ids)
            and math.isfinite(ms)
            and ms > 0,
            (run, i),
        )
        phase = "mixed" if p and d else "decode" if d else "prefill"
        graph = step["cuda_graph_delta"] or {}
        metrics = {
            "steps": 1,
            "rows": len(ids),
            "prefill_tokens": p,
            "decode_tokens": d,
            "gpu_ms": ms,
            "graph_replays": graph.get("replays", 0),
        }
        c.update(metrics)
        c.update({phase + "_" + k: v for k, v in metrics.items()})
    check(seen == owners.keys(), f"Missing step IDs in {run}")


def render(run, summary, counts):
    s, c = summary, counts
    check(c["output_tokens"] == s["output_tokens"] and c["steps"] > 0, (run, s["id"]))
    if not c["preemptions"]:
        check(
            c["decode_tokens"] == c["output_tokens"] - s["requests"]
            and c["prefill_tokens"] + c["effective_reused_tokens"] == c["prompt_tokens"],
            f"Token accounting mismatch in {run}, {s['id']}",
        )
    out = {"tag": run.parent.name, "attempt": run.name}
    for field in (
        "model",
        "input_length",
        "output_length",
        "concurrency",
        "output_tok_s",
        "requests",
        "wall_s",
        "slo_pct",
        "ttft_p95_ms",
        "token_itl_p95_ms",
        "workload_sha256",
    ):
        out[field] = s[field]
    for field in (
        "prompt_tokens",
        "output_tokens",
        "prefix_hits",
        "effective_reused_tokens",
        "preemptions",
        "replayed_tokens",
        "excluded_warmup_steps",
        "steps",
        "rows",
        "prefill_tokens",
        "decode_tokens",
        "gpu_ms",
        "graph_replays",
        *CUMULATIVE,
    ):
        out[field] = c[field]
    out["prefix_hit_pct"] = 100 * c["prefix_hits"] / s["requests"]
    out["effective_reuse_pct"] = 100 * c["effective_reused_tokens"] / c["prompt_tokens"]
    for kind in KINDS:
        for suffix in ("steps", "rows", "prefill_tokens", "decode_tokens", "gpu_ms", "graph_replays"):
            key = kind + "_" + suffix
            out[key] = c[key]
        n = c[kind + "_steps"]
        out[kind + "_avg_batch"] = c[kind + "_rows"] / n if n else None
        out[kind + "_avg_gpu_ms"] = c[kind + "_gpu_ms"] / n if n else None
    return out


def main(root):
    result = []
    for marker in sorted((root / "runs/flex4").glob("*/try*/done.json")):
        run = marker.parent
        cases, owners = index_run(run)
        join_steps(run, cases, owners)
        result.extend(render(run, s, c) for s, c in cases.values())
        print(run, len(cases), "cases", flush=True)
    check(result, f"No completed FlexEngine runs under {root}")
    result.sort(key=lambda r: (r["tag"], r["input_length"], r["output_length"], r["concurrency"], r["attempt"]))
    target = root / "steps.csv"
    with target.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    print(target, len(result), "rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
