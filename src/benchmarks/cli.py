"""Manage a frozen benchmark or replay a workload against a running server."""

from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from weaveinfer.benchmarks import state
from weaveinfer.benchmarks.config import Plan


def options(args, root):
    home = Path(os.getenv("HF_HOME", "~/.cache/huggingface")).expanduser()
    hub = args.hub or Path(os.getenv("HF_HUB_CACHE", str(home / "hub")))
    values = {
        "hub": str(hub.expanduser().absolute()),
        "source": str(args.source.resolve()) if args.source else None,
    }
    for name in ("sglang", "vllm"):
        path = getattr(args, name + "_python") or root.parent / "all5090" / (name + "-env") / "bin/python"
        # Resolving the final symlink would silently switch out of the selected venv.
        values[name + "_python"] = str(path.expanduser().absolute())
    return values


def verify(root, plan, dest=None):
    from weaveinfer.benchmarks.audit import audit
    from weaveinfer.benchmarks.steps import write_steps

    if dest is None:
        summary = audit(root, plan)
        summary["step_groups"] = write_steps(root, plan)
    else:
        from weaveinfer.benchmarks import dashboard

        # Validate every raw trace before publishing any new report files.
        dest.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest) as staging:
            temp = Path(staging)
            summary = audit(root, plan, temp)
            summary["step_groups"] = write_steps(root, plan, temp)
            dashboard.render(temp, plan)
            for file in temp.iterdir():
                file.replace(dest / file.name)
        summary["report"] = str(dest / "dashboard.html")
    print(json.dumps(summary))
    return int(bool(summary["status"].keys() - {"completed", "unsupported"}))


# Keep CUDA and model imports out of offline validation and reporting.
TOOLS = {
    "capacity": ("benchmark_capacity", "Measure sustained HTTP throughput and SLOs"),
    "decode": ("benchmark_decode", "Measure pure decode latency and numerical agreement"),
    "compare-capacity": ("compare_capacity", "Compare matched capacity and decode measurements"),
    "compare-serving": ("compare_serving", "Compare audited serving suites"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in TOOLS:
        module, _ = TOOLS[args[0]]
        return importlib.import_module(f"weaveinfer.benchmarks.{module}").main(args[1:])
    if args[:1] == ["replay"]:
        from weaveinfer.research.benchmark import runner

        return runner.main(args[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name, (_, description) in TOOLS.items():
        sub.add_parser(name, help=description)
    sub.add_parser("replay", help="Replay HTTP workloads against an existing service")
    run = sub.add_parser("run", help="Start a new single-round measurement")
    run.add_argument("--config", required=True, type=Path)
    run.add_argument("--dry-run", action="store_true", help="Validate inputs without writing or using CUDA")
    run.add_argument("--hub", type=Path, help="Local HF hub with pinned snapshots")
    run.add_argument("--vllm-python", type=Path)
    run.add_argument("--sglang-python", type=Path)
    run.add_argument("--source", type=Path, help="Optional checkout of a pinned WeaveInfer release")
    resume = sub.add_parser("resume", help="Retry incomplete cases with the original frozen configuration")
    validate = sub.add_parser("validate", help="Check request traces and recompute metrics without CUDA")
    report = sub.add_parser("report", help="Validate and export CSV, JSON and standalone HTML")
    report.add_argument("--output", type=Path)
    for action in (run, resume, validate, report):
        action.add_argument("--root", type=Path, default=Path("results"))
        action.add_argument("--run-id", required=action is not run)
    for action in (run, resume):
        action.add_argument("--limit", type=int, help="Stop after this many new cases")
    opts = parser.parse_args(args)
    run_id = opts.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_.-]*", run_id):
        parser.error("run-id must be a single folder name")
    if getattr(opts, "limit", None) is not None and opts.limit < 1:
        parser.error("limit must be positive")
    root = opts.root / run_id
    try:
        if opts.action == "run":
            plan = Plan.load(opts.config)
            info = {
                "run_id": run_id,
                "cases": plan.size,
                "requests": plan.size * plan.requests,
                "versions": plan.engines,
                "fingerprint": plan.fingerprint,
            }
            print(json.dumps(info), flush=True)
            if opts.dry_run:
                return 0
            paths = options(opts, root)
            state.freeze(root, plan, paths)
        else:
            plan, paths = state.load(root, resume=opts.action == "resume")
            if opts.action == "validate":
                return verify(root, plan)
            if opts.action == "report":
                return verify(root, plan, opts.output or root / "report")
        from weaveinfer.benchmarks.runner import execute

        return execute(root, plan, paths, limit=opts.limit)
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, IndexError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
