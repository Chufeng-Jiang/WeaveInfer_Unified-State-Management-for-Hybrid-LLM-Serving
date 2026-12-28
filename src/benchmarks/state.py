"""The same per-case selection rules drive restart, verification and step accounting."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

from flexengine.benchmarks.config import Plan
from flexengine.research.experiments.identity import source_digest

FILES = ("aggregate.json", "r1/workload.json", "r1/requests.jsonl", "r1/warmup.jsonl", "r1/summary.json")


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def records(path):
    with path.open(encoding="utf8") as src:
        for line in src:
            yield json.loads(line)


def check(ok, detail):
    if not ok:
        raise ValueError(str(detail))


def atomic(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def source_id(source):
    package = Path(__file__).resolve().parents[1]
    result = {"runner": source_digest(package)}
    if source is not None:
        result["baseline"] = source_digest(Path(source) / "src")
    return result


def freeze(root, plan, options):
    root.mkdir(parents=True, exist_ok=False)
    data = {
        "schema": 1,
        "plan": asdict(plan),
        "revisions": plan.revisions,
        "sources": source_id(options["source"]),
        "options": options,
    }
    atomic(root / "manifest.json", {"sha256": digest(data), **data})


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def load(root, *, resume=False):
    data = obj(root / "manifest.json")
    expected = data.pop("sha256")
    check(data["schema"] == 1 and digest(data) == expected, "changed benchmark manifest")
    plan = Plan(**data["plan"])
    check(plan.revisions == data["revisions"], "changed model revisions")
    options = data["options"]
    if resume:
        check(source_id(options["source"]) == data["sources"], "source changed since this run was created")
    return plan, options


def attempts(root, engine, tag):
    return sorted(
        (p for p in (root / "runs" / engine / tag).glob("try*") if re.fullmatch("try[0-9]+", p.name)),
        key=lambda p: int(p.name[3:]),
    )


def fingerprint(folder, plan):
    files = {key: hashlib.sha256((folder / key).read_bytes()).hexdigest() for key in FILES}
    server = folder.parents[1] / "server/server.json"
    return {
        "config": plan.fingerprint,
        "case": folder.name,
        "server": hashlib.sha256(server.read_bytes()).hexdigest(),
        "artifacts": files,
    }


def selected(trials, case, plan):
    """Reject ambiguous histories. A failed attempt's summary never counts as a commit."""
    chosen = None
    for trial in trials:
        folder = trial / "cases" / case.id
        marker = folder / "complete.json"
        if not marker.is_file():
            continue
        check(obj(marker) == fingerprint(folder, plan), f"modified completed case: {folder}")
        check(chosen is None, f"duplicate completed case {case.id}")
        chosen = trial
    return chosen


def unsupported(trial):
    """Only export recognized failures. Never copy arbitrary log content to reports."""
    path = trial / "server/server.log"
    signature = (
        "OlmoHybridForCausalLM has no SGlang implementation and the "
        "Transformers implementation is not compatible with SGLang."
    )
    if (
        (trial / "error.txt").is_file()
        and path.is_file()
        and not (trial / "cases").exists()
        and signature in path.read_text(encoding="utf8", errors="replace")
    ):
        return signature
    return ""
