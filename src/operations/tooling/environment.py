"""Export installed serving dependencies and optional comparison environments."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.observability.environment import collect_environment
from weaveinfer.operations.paths import ROOT


def check_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(collect_environment(args.device), indent=2, default=str))


def inspect_python(python, engine, device, extras):
    # Keep the venv symlink intact. Isolate the target from the caller's PYTHONPATH.
    helper = Path(__file__).with_name("snapshot.py")
    cmd = [str(python.expanduser().absolute()), "-I", str(helper), engine, device, *extras]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=ROOT)
    if result.returncode:
        reason = result.stderr.strip() or f"exit code {result.returncode}"
        raise ValueError(f"{engine} ({python}): {reason}")
    return json.loads(result.stdout)


def export_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New or empty directory (default: results/environment/<UTC time>)")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Python with WeaveInfer installed")
    parser.add_argument("--device", default="cuda:0", help="Use cpu to skip GPU inspection")
    parser.add_argument("--triton", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--flashinfer", action="store_true", help="Include optional FlashInfer dependencies")
    for engine in ("vllm", "sglang"):
        parser.add_argument(f"--{engine}-python", type=Path, help=f"Also snapshot a separate {engine} environment")
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    output = args.output or ROOT / "results" / "environment" / now.strftime("%Y%m%dT%H%M%S%fZ")
    output = output.expanduser().absolute()
    targets = {"weaveinfer": args.python, "vllm": args.vllm_python, "sglang": args.sglang_python}
    extras = [key for key in ("triton", "flashinfer") if getattr(args, key)]
    try:
        if output.exists() and (not output.is_dir() or any(output.iterdir())):
            parser.error(f"choose a new or empty output directory: {output}")
        for engine, python in targets.items():
            if python is not None and not python.expanduser().is_file():
                parser.error(f"missing {engine} Python executable: {python}")
        snapshots = {
            engine: inspect_python(python, engine, args.device, extras if engine == "weaveinfer" else [])
            for engine, python in targets.items() if python is not None
        }
        data = {
            **snapshots["weaveinfer"]["info"],
            "exported_at": now.isoformat(),
            "model_revisions": MODEL_REVISIONS,
            "comparisons": {k: v["info"] for k, v in snapshots.items() if k != "weaveinfer"},
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as tmp:
            folder = Path(tmp)
            for engine, snapshot in snapshots.items():
                name = "requirements.txt" if engine == "weaveinfer" else f"requirements-{engine}.txt"
                lines = [f"{key}=={version}" for key, version in sorted(snapshot["pins"].items())]
                (folder / name).write_text("\n".join(lines) + "\n", encoding="utf8")
            (folder / "system.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
            folder.rename(output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output": str(output), **data}, indent=2, sort_keys=True))


if __name__ == "__main__":
    export_main()
