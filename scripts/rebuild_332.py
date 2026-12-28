"""Rebuild the frozen 3.3.2 benchmark tree using only Git and Python.

From a checkout containing commit 58408e4:
    python scripts/rebuild_332.py results/baselines/reproduced-332

This version was measured between commits. Preserve its two test_cost332.py
names by running pytest with --import-mode=importlib if testing that snapshot.
"""

import argparse
import hashlib
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = "58408e4031db75cbeab41f3615d37c911fd0324c"
INCLUDE = ("README.md", "pyproject.toml", "data/config", "src", "tests")
PATCH = ROOT / "docs/baselines/3.3.2.patch"
TREE_SHA256 = "6a8cb9442e48729cc9f1e9825980a6d95e56e7df5e53e6b69dc0d519186d380d"


def tree_digest(root: Path) -> str:
    """SHA-256 over sorted, relative-path sha256sum lines (UTF-8, LF)."""
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        file_sum = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{file_sum}  {path.relative_to(root).as_posix()}\n".encode())
    return digest.hexdigest()


def rebuild(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new destination: {destination}")
    archive = subprocess.check_output(["git", "archive", "--format=zip", BASE, *INCLUDE], cwd=ROOT)
    with tempfile.TemporaryDirectory() as temp:
        staging = Path(temp).resolve()
        with ZipFile(io.BytesIO(archive)) as files:
            files.extractall(staging)
        # Never discover an enclosing worktree, even if TMPDIR is under the
        # current checkout. The patch uses zero context to avoid whitespace
        # changes in otherwise empty context lines when checked into Git.
        env = {k: v for k, v in os.environ.items() if k not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
        env["GIT_CEILING_DIRECTORIES"] = str(staging.parent)
        subprocess.run(
            ["git", "apply", "--unidiff-zero", "--whitespace=error-all", str(PATCH)],
            cwd=staging, env=env, check=True,
        )
        actual = tree_digest(staging)
        if actual != TREE_SHA256:
            raise ValueError(f"3.3.2 baseline digest mismatch: {actual}")
        shutil.copytree(staging, destination)
    print(f"Verified FlexEngine 3.3.2 at {destination} (SHA-256 {TREE_SHA256})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory for the 3.3.2 source tree")
    rebuild(parser.parse_args().destination)
