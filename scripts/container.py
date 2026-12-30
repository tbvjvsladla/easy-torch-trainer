#!/usr/bin/env python3
"""Build the training image and run commands in it.

python3 -m scripts.container build
python3 -m scripts.container run -- python3 -m trainer.cli train --config <run.yaml>
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
IMAGE = "easy-torch-trainer:ngc26.11"


class Error(Exception):
    """Raised when this node must not use Docker."""


def _require_docker(manifest: Mapping[str, Any]) -> None:
    if manifest.get("build_method") != "docker" or not manifest.get("docker_capable"):
        raise Error("Docker is forbidden on this node: the manifest does not record build_method: docker")


def run_command(
    manifest: Mapping[str, Any],
    repo_root: pathlib.Path,
    command: Sequence[str],
    network: bool = False,
    name: str | None = None,
) -> list[str]:
    """Return the docker command that runs a command in the training image.

    The repository and the NAS folders keep their host paths, so one run configuration is valid on both
    sides. The NAS is read-only, and without a network nothing can be downloaded or uploaded.

    Args:
        manifest: Parsed output/<topology>/manifest.yaml.
        repo_root: Repository to mount as the working directory.
        command: Command to run in the container.
        network: Allow network access, which experiment tracking needs.
        name: Container name; Docker refuses a second container with the same name.

    Raises:
        Error: If the manifest records a node without Docker.
    """
    _require_docker(manifest)
    mount_keys = ("nas_model_path", "nas_dataset_path", "custom_model_path", "custom_dataset_path")
    data_paths = list(dict.fromkeys(str(manifest[key]) for key in mount_keys if manifest.get(key)))
    return [
        *("docker", "run", "--rm", "--init", "--pull", "never", "--gpus", "all", "--shm-size", "8g"),
        *("--network", "bridge" if network else "none"),
        *(("--name", name) if name else ()),
        # If memory runs out, the kernel stops the training before anything else on the host.
        *("--oom-score-adj", "800"),
        *(
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "--env",
            "HOME=/tmp",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
        ),
        *(argument for path in data_paths for argument in ("--volume", f"{path}:{path}:ro")),
        *("--volume", f"{repo_root}:{repo_root}", "--workdir", str(repo_root)),
        IMAGE,
        *command,
    ]


def remove(name: str) -> None:
    """Stop and remove a container; nothing happens if there is none."""
    subprocess.run(["docker", "rm", "--force", name], check=False, capture_output=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Build the image or run a command in it."""
    parser = argparse.ArgumentParser(prog="python3 -m scripts.container")
    parser.add_argument("--manifest", type=pathlib.Path, default=REPO_ROOT / "output/single/manifest.yaml")
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("build", help="Build the training image; downloads the NGC base if it is missing.")
    run = actions.add_parser("run", help="Run a command in the training image.")
    run.add_argument("--network", action="store_true", help="Allow network access, for example for W&B.")
    run.add_argument("command", nargs="+", help="Command after '--'.")
    args = parser.parse_args(argv)

    manifest = yaml.safe_load(args.manifest.read_text(encoding="utf-8"))
    if args.action == "build":
        _require_docker(manifest)
        command = ["docker", "build", "--tag", IMAGE, str(REPO_ROOT / "docker")]
    else:
        command = run_command(manifest, REPO_ROOT, args.command, network=args.network)
    return subprocess.run(command, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
