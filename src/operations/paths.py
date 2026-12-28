"""Keep experiment output outside installed packages."""

from pathlib import Path

_PACKAGE = Path(__file__).resolve().parents[1]
ROOT = _PACKAGE.parent if _PACKAGE.name == "src" else Path.cwd()
