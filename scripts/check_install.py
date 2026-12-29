"""Run from outside the checkout after installing the built wheel."""
from importlib import metadata, util
from pathlib import Path

import weaveinfer
from weaveinfer.core.config import EngineConfig
from weaveinfer.engine.runtime import Engine
from weaveinfer.operations.paths import ROOT
from weaveinfer.serving.api.server import app


def main():
    dist = metadata.distribution("weaveinfer-runtime")
    if not Path(weaveinfer.__file__).samefile(dist.locate_file("weaveinfer/__init__.py")):
        raise RuntimeError("A source checkout shadowed the installed wheel")
    if app.title != "WeaveInfer":
        raise RuntimeError("Unexpected service title")
    if app.version != dist.version or weaveinfer.__version__ != dist.version:
        raise RuntimeError("Package, service and distribution versions differ")
    if not callable(EngineConfig) or not callable(Engine):
        raise TypeError("Invalid engine interface")
    if ROOT != Path.cwd():
        raise RuntimeError("Installed wheel must export artifacts in the working directory")
    for obsolete in ("_compat", "engine.config", "engine.kv_cache", "inference", "operations.observability"):
        if util.find_spec(f"weaveinfer.{obsolete}") is not None:
            raise RuntimeError(f"Wheel contains obsolete module {obsolete}")
    entries = [e for e in dist.entry_points if e.group == "console_scripts"]
    for name in ("research.experiments.matrix", "research.experiments.runner", "research.analysis.results"):
        if util.find_spec(f"weaveinfer.{name}") is not None:
            raise RuntimeError(f"Wheel contains retired experiment module {name}")
    if any("proposal" in e.name or "warm-benchmarks" in e.name for e in entries):
        raise RuntimeError("Obsolete experiment entry point")
    if not entries or not all(e.name.split("-")[0] == "weaveinfer" and callable(e.load()) for e in entries):
        raise RuntimeError("Unusable console entry point")
    print(f"Verified WeaveInfer {dist.version} and {len(entries)} console entry points")


if __name__ == "__main__":
    main()
