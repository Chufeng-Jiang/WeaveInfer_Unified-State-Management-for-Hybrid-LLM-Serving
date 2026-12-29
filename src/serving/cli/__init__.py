"""Unified command-line entry point for WeaveInfer operations."""
from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence

COMMANDS = {
    "serve": ("weaveinfer.serving.cli.server", "main", "Start the OpenAI-compatible inference server"),
    "benchmark": ("weaveinfer.benchmarks.cli", "main", "Run and compare serving, capacity and decode benchmarks"),
    "production": ("weaveinfer.research.benchmark.production", "main", "Plan, run or audit cross-engine benchmarks"),
    "suite": ("weaveinfer.research.experiments.suite", "main", "Run an isolated, resumable production plan"),
    "soak": ("weaveinfer.research.experiments.soak", "main", "Check stream cancellation and resource stability"),
    "compare-versions": ("weaveinfer.research.experiments.compare_versions", "main", "Compare CUDA Graph modes in the current WeaveInfer checkout"),
    "analyze-versions": ("weaveinfer.research.analysis.compare_versions", "main", "Verify and summarize version comparisons"),
    "cross-arch": ("weaveinfer.research.experiments.cross_arch", "main", "Compare policies across model families"),
    "check-env": ("weaveinfer.operations.tooling.environment", "check_main", "Validate the CUDA environment"),
    "export-env": ("weaveinfer.operations.tooling.environment", "export_main", "Export runtime pins and optional vLLM or SGLang snapshots"),
}


def usage() -> str:
    lines = ["usage: weaveinfer <command> [options]", "", "commands:"]
    width = max(map(len, COMMANDS))
    lines.extend(f"  {name:<{width}}  {description}" for name, (_, _, description) in COMMANDS.items())
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments[0] in {"-h", "--help"}:
        print(usage())
        return
    command = arguments.pop(0)
    if command not in COMMANDS:
        raise SystemExit(f"unknown command: {command}\n\n{usage()}")
    module_name, function_name, _ = COMMANDS[command]
    module = importlib.import_module(module_name)
    sys.argv = [f"weaveinfer {command}", *arguments]
    result = getattr(module, function_name)()
    if isinstance(result, int) and result != 0:
        raise SystemExit(result)


if __name__ == "__main__":
    main()
