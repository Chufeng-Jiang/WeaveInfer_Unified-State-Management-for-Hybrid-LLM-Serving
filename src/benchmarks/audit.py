"""Assemble reports strictly from eligible case attempts and keep all failure records."""

import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import combinations

from flexengine.benchmarks import state
from flexengine.benchmarks.verify import verify_case, verify_server, verify_trace


def collect(root, plan):
    results, launches, issues = [], [], []
    by_shape = defaultdict(dict)
    for tag, model in plan.models.items():
        for engine, version in plan.engines.items():
            attempts = state.attempts(root, engine, tag)
            unsupported = {trial: state.unsupported(trial) for trial in attempts}
            groups = defaultdict(dict)
            for case, seed in plan.matrix(tag, engine):
                row = {
                    **asdict(case),
                    "tag": tag,
                    "version": version,
                    "id": case.id,
                    "dtype": "bfloat16",
                    "revision": plan.revisions[model],
                    "seed": seed,
                    "warmup": plan.warmup,
                    "rate": plan.rate,
                    "expected_requests": plan.requests,
                    "ttft_slo_ms": plan.ttft_slo_ms,
                    "itl_slo_ms": plan.itl_slo_ms,
                    "attempt": "",
                    "status": "missing",
                    "audited": False,
                    "workload_sha256": "",
                }
                chosen = state.selected(attempts, case, plan)
                if chosen:
                    row["attempt"] = chosen.name
                    groups[chosen][case] = row
                else:
                    for trial in attempts:
                        path = trial / "cases" / case.id
                        if (path / "error.txt").exists():
                            row.update(status="failed", attempt=trial.name)
                        elif path.exists():
                            row.update(status="incomplete", attempt=trial.name)
                        elif (trial / "error.txt").exists() and not row["attempt"]:
                            row.update(
                                status="unsupported" if unsupported[trial] else "not_run_after_error",
                                attempt=trial.name,
                            )
                results.append(row)
                by_shape[model, case.input_length, case.output_length, case.concurrency][engine] = row
            for trial, group in groups.items():
                ids = {}
                try:
                    metadata = verify_server(trial / "server", next(iter(group)), plan)
                    launches.append({"tag": tag, "attempt": trial.name, **metadata})
                    for case, row in group.items():
                        item = trial / "cases" / case.id / "r1"
                        values = verify_case(item, case, row["seed"], ids, plan)
                        row.update(
                            values, status="completed" if values["failures"] == 0 else "partial", audited=True
                        )
                    if engine == "flexengine":
                        verify_trace(trial / "server/trace/requests.jsonl", ids)
                except Exception as exc:
                    raise ValueError(f"invalid {engine}/{tag}/{trial.name}: {exc}") from exc
            for trial in attempts:
                server_info = trial / "server/server.json"
                issues.append(
                    {
                        "engine": engine,
                        "tag": tag,
                        "attempt": trial.name,
                        "completed_files": len(groups[trial]),
                        "run_error": (trial / "error.txt").exists(),
                        "unsupported_reason": unsupported[trial],
                        "invalid_prompt_length": any(
                            "prompt tokens, server used" in file.read_text(encoding="utf8")
                            for file in trial.glob("cases/*/error.txt")
                        ),
                        "case_errors": len(list(trial.glob("cases/*/error.txt"))),
                        "server_ready": server_info.is_file() and "startup_seconds" in state.obj(server_info),
                        "done": (trial / "done.json").exists(),
                    }
                )
    return results, pairs(by_shape), launches, issues


def pairs(by_shape):
    table = []
    for (model, length, output, c), engines in by_shape.items():
        hashes = {r["workload_sha256"] for r in engines.values() if r["audited"]}
        state.check(len(hashes) < 2, f"workload mismatch across engines: {model} {length}/{output} C{c}")
        for a, b in combinations(engines, 2):
            lhs, rhs = engines[a], engines[b]
            matched = lhs["audited"] and rhs["audited"]
            valid = (
                matched
                and lhs["status"] == rhs["status"] == "completed"
                and min(lhs["output_tokens"], rhs["output_tokens"]) > 0
            )
            item = {
                "model": model,
                "input_length": length,
                "output_length": output,
                "concurrency": c,
                "engine_a": a,
                "engine_b": b,
                "status_a": lhs["status"],
                "status_b": rhs["status"],
                "matched": matched,
                "comparable": valid,
                "both_at_output_limit": valid
                and lhs["output_tokens"] == rhs["output_tokens"] == lhs["expected_requests"] * output,
                "output_volume_gap_pct": (
                    100
                    * abs(lhs["output_tokens"] - rhs["output_tokens"])
                    / max(lhs["output_tokens"], rhs["output_tokens"])
                    if valid
                    else None
                ),
                "workload_sha256": lhs["workload_sha256"] if matched else "",
            }
            for k in (
                "completed",
                "failures",
                "output_tokens",
                "mean_output_tokens",
                "output_tok_s",
                "goodput_rps",
                "slo_pct",
                "ttft_p95_ms",
                "dispatch_ttft_p95_ms",
                "sse_gap_p95_ms",
                "latency_p95_ms",
            ):
                x, y = lhs.get(k), rhs.get(k)
                item["a_" + k], item["b_" + k] = x, y
                if k not in ("completed", "failures", "slo_pct"):
                    item["a_vs_b_" + k + "_pct"] = 100 * (x / y - 1) if valid and x is not None and y else None
            item["slo_a_minus_b_pp"] = lhs["slo_pct"] - rhs["slo_pct"] if valid else None
            table.append(item)
    return table


def save(file, rows, keys=()):
    fields = dict.fromkeys([*keys, *(k for row in rows for k in row)])
    with file.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(root, plan, dest=None):
    runs, paired, launches, attempts = collect(root, plan)
    summary = {
        "expected": len(runs),
        "status": dict(Counter(r["status"] for r in runs)),
        "requests": sum(r.get("requests", 0) for r in runs),
        "completed_requests": sum(r.get("completed", 0) for r in runs),
        "comparable_pairs": sum(r["comparable"] for r in paired),
        "pairs_at_output_limit": sum(r["both_at_output_limit"] for r in paired),
    }
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=True)
        save(
            dest / "runs.csv",
            runs,
            [
                "tag",
                "model",
                "engine",
                "version",
                "input_length",
                "output_length",
                "concurrency",
                "status",
                "requests",
                "completed",
                "failures",
                "wall_s",
                "output_tokens",
                "output_tok_s",
                "slo_pct",
                "goodput_rps",
                "ttft_p95_ms",
                "dispatch_ttft_p95_ms",
                "sse_gap_p95_ms",
            ],
        )
        save(dest / "comparisons.csv", paired)
        save(dest / "attempts.csv", attempts, ["engine", "tag", "attempt"])
        (dest / "servers.json").write_text(json.dumps(launches, indent=2, allow_nan=False) + "\n", encoding="utf8")
        (dest / "audit.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return summary
