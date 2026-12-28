"""Run from outside the checkout after installing the built wheel."""
from importlib import metadata, util
from pathlib import Path

import flexengine
from flexengine.core.config import EngineConfig
from flexengine.engine.runtime import Engine
from flexengine.operations.paths import ROOT
from flexengine.serving.api.server import app


def main():
    dist = metadata.distribution("flexengine-runtime")
    if not Path(flexengine.__file__).samefile(dist.locate_file("flexengine/__init__.py")):
        raise RuntimeError("A source checkout shadowed the installed wheel")
    if app.version != dist.version or flexengine.__version__ != dist.version:
        raise RuntimeError("Package, service and distribution versions differ")
    if not callable(EngineConfig) or not callable(Engine):
        raise TypeError("Invalid engine interface")
    if ROOT != Path.cwd():
        raise RuntimeError("Installed wheel must export artifacts in the working directory")
    for obsolete in ("_compat", "engine.config", "engine.kv_cache", "inference", "operations.observability"):
        if util.find_spec(f"flexengine.{obsolete}") is not None:
            raise RuntimeError(f"Wheel contains obsolete module {obsolete}")
    entries = [e for e in dist.entry_points if e.group == "console_scripts"]
    if not entries or not all(callable(e.load()) for e in entries):
        raise RuntimeError("Unusable console entry point")
    print(f"Verified FlexEngine {dist.version} and {len(entries)} console entry points")


if __name__ == "__main__":
    main()
