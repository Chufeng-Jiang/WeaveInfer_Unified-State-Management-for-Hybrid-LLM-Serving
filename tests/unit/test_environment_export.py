"""Runtime pins and optional comparison snapshots must stay isolated."""
import json
import sys
from types import SimpleNamespace

import pytest

from weaveinfer.operations.tooling import environment, snapshot


def test_export_tracks_transitive_extras_and_runtime_markers(monkeypatch):
    dependencies = {
        "weaveinfer-runtime": ["API[standard]", "ignored; extra == 'dev'", "triton; extra == 'triton'"],
        "api": ["http-core>=1", "fast_io; extra == 'standard'"],
        "http-core": ["api", "unused; python_version < '3'"],
    }
    monkeypatch.setattr(snapshot.metadata, "requires", dependencies.get)
    monkeypatch.setattr(snapshot.metadata, "version", lambda name: "1.2")
    assert snapshot.runtime_packages(["triton"]) == dict.fromkeys(["api", "http-core", "fast-io", "triton"], "1.2")
    assert "triton" not in snapshot.runtime_packages()
    dependencies["api"] = ["http-core>=2"]
    with pytest.raises(ValueError, match="does not satisfy"):
        snapshot.runtime_packages()


def test_default_export_is_runtime_only(tmp_path, monkeypatch):
    def inspect(python, engine, device, extras):
        assert engine == "weaveinfer" and extras == ["triton"] and device == "cpu"
        return {"info": {"gpu": None}, "pins": {"torch": "2", "accelerate": "1"}}

    monkeypatch.setattr(environment, "inspect_python", inspect)
    monkeypatch.setattr(environment, "ROOT", tmp_path)
    environment.export_main(["--device", "cpu"])
    folder, = (tmp_path / "results/environment").iterdir()
    assert {p.name for p in folder.iterdir()} == {"requirements.txt", "system.json"}
    assert (folder / "requirements.txt").read_text() == "accelerate==1\ntorch==2\n"
    info = json.loads((folder / "system.json").read_text())
    assert info["comparisons"] == {} and info["gpu"] is None


def test_comparison_environments_are_separate(tmp_path, monkeypatch):
    def inspect(python, engine, device, extras):
        assert extras == (["flashinfer"] if engine == "weaveinfer" else [])
        return {"info": {"version": "1"}, "pins": {engine: "1"}}

    monkeypatch.setattr(environment, "inspect_python", inspect)
    environment.export_main(["--output", str(tmp_path), "--no-triton", "--flashinfer",
                             "--vllm-python", sys.executable, "--sglang-python", sys.executable])
    info = json.loads((tmp_path / "system.json").read_text())
    assert set(info["comparisons"]) == {"vllm", "sglang"}
    for name in info["comparisons"]:
        assert (tmp_path / f"requirements-{name}.txt").read_text() == f"{name}==1\n"


def test_failed_export_never_mixes_snapshots(tmp_path):
    output = tmp_path / "out"
    with pytest.raises(SystemExit):
        environment.export_main(["--output", str(output), "--vllm-python", str(tmp_path / "missing")])
    assert not output.exists()
    output.mkdir()
    existing = output / "system.json"
    existing.write_text("unchanged")
    with pytest.raises(SystemExit):
        environment.export_main(["--output", str(output)])
    assert existing.read_text() == "unchanged"


def test_comparison_export_uses_distribution_metadata_only(monkeypatch):
    dist = SimpleNamespace(metadata={"Name": "Example_Package"}, version="1.0")
    monkeypatch.setattr(snapshot.metadata, "distributions", lambda: [dist])
    monkeypatch.setattr(snapshot.metadata, "version", lambda name: "0.3")
    result = snapshot.snapshot("sglang", "cpu", [])
    assert result["pins"] == {"example-package": "1.0"}
    assert result["info"]["version"] == "0.3"
