"""Run the pinned trainer's runtime tests against the installed Akiki package.

Tests generate synthetic checkpoints locally. No model files are downloaded.
The standalone API import test is covered by Akiki's bundled facade tests.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Run synthetic training tests from the configured local source revision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", required=True, type=Path)
    arguments = parser.parse_args()
    specification = json.loads((ROOT / "training-source.json").read_text())
    with tempfile.TemporaryDirectory(prefix="akiki-training-tests-") as directory:
        destination = Path(directory)
        for name in ("conftest.py", "test_training.py", "test_intents.py", "test_results.py"):
            data = subprocess.check_output(
                [
                    "git",
                    "-C",
                    str(arguments.training_dir),
                    "show",
                    f"{specification['revision']}:tests/{name}",
                ]
            ).decode("utf-8")
            data = data.replace("akiki_training", "akiki._training")
            data = data.replace("akiki-training", "akiki[training]")
            (destination / name).write_text(data)
        environment = os.environ | {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "AKIKI_MINILM_TEST_RUST": "1",
        }
        environment.pop("PYTHONPATH", None)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-rs",
                "-p",
                "no:cacheprovider",
                "-k",
                "not public_intent_api_imports_without_training_or_inference_dependencies",
            ],
            cwd=destination,
            env=environment,
        )
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
