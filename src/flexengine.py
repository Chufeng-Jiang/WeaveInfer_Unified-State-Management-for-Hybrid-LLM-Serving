"""Make PYTHONPATH=src resolve the same package as a wheel installation."""

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

if __name__ == "flexengine":
    spec = spec_from_file_location(__name__, Path(__file__).with_name("__init__.py"))
    package = module_from_spec(spec)
    sys.modules[__name__] = package
    spec.loader.exec_module(package)

elif __name__ == "__main__":
    from flexengine.serving.cli import main

    main()
