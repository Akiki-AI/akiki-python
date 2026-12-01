"""Verify reproducible bundling without copying unrelated checkout files."""

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
specification = importlib.util.spec_from_file_location(
    "bundle_training", ROOT / "tools/bundle_training.py"
)
bundler = importlib.util.module_from_spec(specification)
specification.loader.exec_module(bundler)


@pytest.fixture
def training_source(tmp_path):
    checkout = tmp_path / "training"
    package = checkout / "src/akiki_training"
    package.mkdir(parents=True)
    (package / "__init__.py").write_bytes(
        b'"""Install the ``ariadne`` extra."""\r\n__version__ = "0.1.0"\r\n'
    )
    (package / "api.py").write_bytes(b'VALUE = "committed"\r\n')
    (checkout / "LICENSE").write_text("Synthetic test license\n")
    for arguments in (
        ["init"],
        ["config", "core.autocrlf", "false"],
        ["add", "."],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-m",
            "Fixture",
        ],
    ):
        subprocess.run(["git", "-C", str(checkout), *arguments], check=True, capture_output=True)
    revision = subprocess.check_output(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
    ).strip()
    root = tmp_path / "akiki"
    root.mkdir()
    (root / "pyproject.toml").write_text('[project]\nversion = "0.3.1"\n')
    (root / "training-source.json").write_text(
        json.dumps({"repository": "test/training", "revision": revision})
    )
    return checkout, root


def test_bundle_reads_the_pinned_git_objects_and_ignores_local_files(training_source):
    checkout, root = training_source
    (checkout / "src/akiki_training/api.py").write_text('VALUE = "uncommitted"\n')
    (checkout / "src/akiki_training/untracked.py").write_text("LOCAL = True\n")
    (checkout / "local-experiment.json").write_text("{}")
    destination = bundler.bundle_training(checkout, root, update_manifest=True)
    assert (destination / "api.py").read_text() == 'VALUE = "committed"\n'
    assert not (destination / "untracked.py").exists()
    assert not (root / "src/akiki_training").exists()
    receipt = json.loads((destination / "_source.json").read_text())
    assert receipt["package"] == "akiki._training"
    assert set(receipt["files"]) == {"__init__.py", "api.py", "LICENSE"}
    assert '__version__ = "0.3.1"' in (destination / "__init__.py").read_text()
    assert "``training`` extra" in (destination / "__init__.py").read_text()
    before = (destination / "_source.json").read_bytes()
    bundler.bundle_training(checkout, root)
    assert (destination / "_source.json").read_bytes() == before


def test_bundle_rejects_source_hash_drift(training_source):
    checkout, root = training_source
    bundler.bundle_training(checkout, root, update_manifest=True)
    path = root / "training-source.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["api.py"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="staged training bytes differ"):
        bundler.bundle_training(checkout, root)
