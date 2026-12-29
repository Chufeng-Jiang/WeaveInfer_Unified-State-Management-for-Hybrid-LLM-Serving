"""Inspect the selected interpreter, including environments created without pip."""
from __future__ import annotations

import json
import platform
import re
import sys
from importlib import metadata


def runtime_packages(extras=()):
    """Follow installed runtime dependencies, including transitive extras and markers."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    root = "weaveinfer-runtime"
    pending = [(root, ""), *((root, extra) for extra in extras)]
    visited = set()
    pins = {}
    while pending:
        name, extra = pending.pop()
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        for spec in metadata.requires(name) or ():
            req = Requirement(spec)
            if req.marker and not req.marker.evaluate({"extra": extra}):
                continue
            key = canonicalize_name(req.name)
            version = metadata.version(key)
            if not req.specifier.contains(version, prereleases=True):
                raise ValueError(f"{key} {version} does not satisfy {spec}")
            pins[key] = version
            pending.extend((key, flag) for flag in req.extras | {""})
    return pins


def snapshot(engine, device, extras):
    if engine == "weaveinfer":
        import torch

        from weaveinfer.observability.environment import collect_environment

        pins = runtime_packages(extras)
        info = collect_environment(device)
        info["weaveinfer-runtime"] = metadata.version("weaveinfer-runtime")
        info["extras"] = extras
        info["cudnn"] = torch.backends.cudnn.version()
        for name in ("accelerate", "fastapi", "uvicorn", "triton", "flashinfer-python"):
            if name in pins:
                info[name] = pins[name]
    else:
        # Never import an external engine into the serving process or emit its
        # installation URLs, which may include private paths or credentials.
        info = {"python": platform.python_version(), "version": metadata.version(engine)}
        pins = {
            re.sub(r"[-_.]+", "-", dist.metadata["Name"]).lower(): dist.version
            for dist in metadata.distributions() if dist.metadata["Name"]
        }
    info["package_count"] = len(pins)
    return {"info": info, "pins": pins}


if __name__ == "__main__":
    try:
        print(json.dumps(snapshot(sys.argv[1], sys.argv[2], sys.argv[3:])))
    except (metadata.PackageNotFoundError, ImportError, ValueError) as exc:
        sys.exit(str(exc))
