"""Export both reproducible Python environments and host/GPU metadata."""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path

from weaveinfer.models.revisions import MODEL_REVISIONS
from weaveinfer.observability.environment import collect_environment
from weaveinfer.operations.paths import ROOT


def command(*args: str) -> str:
    result = subprocess.run(args, cwd=ROOT, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def freeze(python: Path, destination: Path) -> int:
    text = command(str(python), "-m", "pip", "freeze")
    destination.write_text(text + "\n", encoding="utf8")
    return len(text.splitlines())


def check_main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(collect_environment(args.device), indent=2, default=str))


def export_main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "environment")
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--vllm-python", type=Path, default=ROOT / ".venv-vllm" / "bin" / "python")
    args = parser.parse_args()
    output = args.output.absolute()
    main, vllm = args.python.absolute(), args.vllm_python.absolute()
    for path in (main, vllm):
        if not path.is_file():
            parser.error(f"missing Python executable {path}")
    output.mkdir(parents=True, exist_ok=True)
    main_count = freeze(main, output / "requirements-weaveinfer.txt")
    vllm_count = freeze(vllm, output / "requirements-vllm.txt")
    torch_data = json.loads(
        command(
            str(main),
            "-c",
            "import json,platform,torch; print(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version()}))",
        )
    )
    gpu = command(
        "nvidia-smi", "--query-gpu=name,driver_version,memory.total,compute_cap",
        "--format=csv,noheader,nounits",
    )
    data = {
        "exported_date": date.today().isoformat(),
        "platform": platform.platform(),
        "gpu": gpu,
        **torch_data,
        "triton": command(str(main), "-c", "import triton; print(triton.__version__)"),
        "transformers": command(str(main), "-c", "import transformers; print(transformers.__version__)"),
        "vllm": command(str(vllm), "-c", "import vllm; print(vllm.__version__)"),
        "package_counts": {"weaveinfer": main_count, "vllm": vllm_count},
        "model_revisions": MODEL_REVISIONS,
    }
    (output / "system.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf8")
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    export_main()
