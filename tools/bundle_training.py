"""Stage a pinned training source revision inside the Akiki package.

Use an existing local checkout. This command does not fetch source or models.
Only tracked Python modules and the license enter the generated package.
"""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bundle_training(
    checkout: Path, root: Path = ROOT, *, revision: str | None = None, update_manifest=False
) -> Path:
    """Write the internal training package from the configured source commit."""
    specification = json.loads((root / "training-source.json").read_text())
    if revision is not None:
        if not update_manifest:
            raise ValueError("Changing the source revision requires --update-manifest")
        specification["revision"] = revision
    revision = specification["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("The training revision must be a complete commit SHA")

    def git(*arguments):
        return subprocess.check_output(["git", "-C", str(checkout), *arguments])

    git("cat-file", "-e", f"{revision}^{{commit}}")
    prefix = "src/akiki_training/"
    paths = git("ls-tree", "-r", "--name-only", revision, "--", prefix).decode().splitlines()
    paths = [path for path in paths if path.endswith(".py")]
    if prefix + "__init__.py" not in paths:
        raise ValueError("The pinned source does not contain the training package")
    version = re.search(r'^version = "([^"]+)"$', (root / "pyproject.toml").read_text(), re.M)[1]
    destination = root / "src/akiki/_training"
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    hashes = {}
    for path in paths:
        relative = Path(path.removeprefix(prefix))
        text = git("show", f"{revision}:{path}").decode("utf-8").replace("\r\n", "\n")
        text = text.replace("akiki_training", "akiki._training")
        text = text.replace("akiki-training[ariadne]", "akiki[training]")
        text = text.replace("``ariadne`` extra", "``training`` extra")
        text = text.replace('prog="akiki-training"', 'prog="python -m akiki.training"')
        text = text.replace(
            '"Install the ariadne extra from an authorized local "\n'
            '            "akiki-training checkout or wheel."',
            "\"Install the training runtimes with: pip install 'akiki[training]'\"",
        )
        if relative == Path("__init__.py"):
            text, count = re.subn(
                r'^__version__ = "[^"]+"$', f'__version__ = "{version}"', text, flags=re.M
            )
            if count != 1:
                raise ValueError("The training package must declare one version")
        data = text.encode("utf-8")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        hashes[relative.as_posix()] = hashlib.sha256(data).hexdigest()
    license_data = git("show", f"{revision}:LICENSE")
    (destination / "LICENSE").write_bytes(license_data)
    hashes["LICENSE"] = hashlib.sha256(license_data).hexdigest()
    if not update_manifest and "files" in specification and hashes != specification["files"]:
        raise ValueError("The staged training bytes differ from training-source.json")
    if update_manifest:
        specification["files"] = hashes
        (root / "training-source.json").write_bytes(
            (json.dumps(specification, indent=2) + "\n").encode("utf-8")
        )
    receipt = specification | {"package": "akiki._training", "files": hashes}
    (destination / "_source.json").write_bytes(
        (json.dumps(receipt, sort_keys=True, indent=2) + "\n").encode("utf-8")
    )
    return destination


def main():
    """Stage the configured training source from a local checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", required=True, type=Path)
    parser.add_argument("--revision", help="Tested source commit to select with --update-manifest")
    parser.add_argument(
        "--update-manifest", action="store_true", help="Record the selected source hashes"
    )
    arguments = parser.parse_args()
    destination = bundle_training(
        arguments.training_dir.expanduser().resolve(),
        revision=arguments.revision,
        update_manifest=arguments.update_manifest,
    )
    print(f"Bundled training source at {destination}")


if __name__ == "__main__":
    main()
