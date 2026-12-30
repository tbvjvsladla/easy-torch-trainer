#!/usr/bin/env python3
"""Push the current branch, after checks that do not depend on anyone's memory.

  python3 -m scripts.publish              # show what would be pushed
  python3 -m scripts.publish --approved   # push it, once the user has approved that plan

If envs/.env has a GIT_PAT_TOKEN and the remote is on GitHub, the token is used. Otherwise git uses the
credentials of this machine: a credential helper for an HTTPS remote, a key for an SSH remote. History is
never overwritten.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import os
import pathlib
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence

from trainer import envfile

logger = logging.getLogger(__name__)

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TOKEN_NAME = "GIT_PAT_TOKEN"  # noqa: S105 - the name of the variable, not a token.
TOKEN_METHOD = TOKEN_NAME
MACHINE_METHOD = "git credentials"

_GITHUB = re.compile(r"(https://github\.com/|git@github\.com:|ssh://git@github\.com/)")
_KNOWN_SECRETS = re.compile(
    rb"gh[pousr]_[A-Za-z0-9]{20}|github_pat_[A-Za-z0-9_]{16}|hf_[A-Za-z0-9]{30}|wandb_v1_[A-Za-z0-9_]{20}"
    rb"|sk-[A-Za-z0-9_-]{32}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
)
# Shorter values, such as "none", appear in ordinary text.
_MIN_SECRET_LENGTH = 8


class Error(Exception):
    """Raised when nothing may be pushed, or when the remote refused the push."""


@dataclasses.dataclass(frozen=True)
class Plan:
    """What a push would do.

    Attributes:
        remote: Name of the remote.
        address: Address of the remote.
        branch: Branch to push, under the same name on the remote.
        commits: Commits that the remote does not have yet.
        files: Files in the newest commit.
        uncommitted: Changed or new files that are not part of the push.
        authors: Names and addresses in the unpublished commits; on a public remote everyone sees them.
        method: How git signs in.
    """

    remote: str
    address: str
    branch: str
    commits: int
    files: int
    uncommitted: int
    authors: tuple[str, ...]
    method: str


def _git(
    repo: pathlib.Path, *arguments: str, environment: Mapping[str, str] | None = None
) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo,
        check=False,
        capture_output=True,
        stdin=subprocess.DEVNULL,
        env=os.environ | {"GIT_TERMINAL_PROMPT": "0"} | (environment or {}),
        # Without a terminal, ssh fails instead of waiting for a passphrase that an agent cannot type.
        start_new_session=True,
    )


def _read(repo: pathlib.Path, *arguments: str) -> str:
    """Return the output of a git command, or an empty string if it fails."""
    result = _git(repo, *arguments)
    return result.stdout.decode(errors="replace").strip() if result.returncode == 0 else ""


def _require_identity(repo: pathlib.Path) -> None:
    missing = [key for key in ("user.name", "user.email") if not _read(repo, "config", "--get", key)]
    if missing:
        commands = "; ".join(f'git config --global {key} "<value>"' for key in missing)
        raise Error(f"git does not know who you are: {', '.join(missing)} is not set. Run: {commands}")


def _address(repo: pathlib.Path, remote: str) -> str:
    address = _read(repo, "remote", "get-url", "--push", remote)
    if not address:
        raise Error(f"There is no remote {remote!r}. Run: git remote add {remote} <address>")
    if re.match(r"https?://[^/]*@", address):
        raise Error(f"The address of remote {remote!r} contains a user name or token; remove it")
    return address


def _local_secrets() -> list[bytes]:
    path = envfile.DEFAULT_ENV_PATH
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    values = [line.partition("=")[2].strip().strip("'\"") for line in lines if not line.startswith("#")]
    return [value.encode() for value in values if len(value) >= _MIN_SECRET_LENGTH]


def _refuse_private_content(repo: pathlib.Path, unpublished: Sequence[str]) -> None:
    ignored = _read(repo, "ls-files", "--cached", "--ignored", "--exclude-standard").splitlines()
    if ignored:
        raise Error(f"Local-only files are committed: {', '.join(ignored[:5])}")
    changes = _git(
        repo, "-c", "core.quotePath=false", "log", "-p", "-m", "--text", "--no-ext-diff", *unpublished
    )
    if changes.returncode:
        raise Error("The unpublished commits cannot be read, so they were not checked for secrets")
    secrets = _local_secrets()
    name = "a commit message"
    for line in changes.stdout.splitlines():
        if line.startswith(b"commit "):
            name = "a commit message"
        elif line.startswith((b"+++ b/", b"--- a/")):
            name = line[6:].decode(errors="replace")
        if _KNOWN_SECRETS.search(line) or any(secret in line for secret in secrets):
            raise Error(f"An unpublished commit contains a secret in {name}; remove it from the history")


def prepare(repo: pathlib.Path, remote: str) -> Plan:
    """Check everything that can be checked without the network, and return what a push would do.

    Raises:
        Error: If the identity, the remote or a commit is missing, or if private content would be published.
    """
    _require_identity(repo)
    address = _address(repo, remote)
    branch = _read(repo, "symbolic-ref", "--short", "HEAD")
    if not branch or not _read(repo, "rev-parse", "--verify", "HEAD"):
        raise Error("There is no branch with a commit to push")
    unpublished = ["HEAD", "--not", f"--remotes={remote}"]
    _refuse_private_content(repo, unpublished)
    people = _read(repo, "log", "--format=%an <%ae>%n%cn <%ce>", *unpublished)
    use_token = bool(_GITHUB.match(address) and envfile.read_env_value(TOKEN_NAME))
    return Plan(
        remote=remote,
        address=address,
        branch=branch,
        commits=int(_read(repo, "rev-list", "--count", *unpublished)),
        files=len(_read(repo, "ls-tree", "-r", "--name-only", "HEAD").splitlines()),
        uncommitted=len(_read(repo, "status", "--porcelain").splitlines()),
        authors=tuple(sorted({*people.splitlines()})),
        method=TOKEN_METHOD if use_token else MACHINE_METHOD,
    )


def authentication(plan: Plan) -> tuple[list[str], dict[str, str]]:
    """Return git options and environment variables that sign in as the plan says.

    The token only travels through the environment, so it is in no process list and no configuration file.
    """
    if plan.method != TOKEN_METHOD:
        return [], {}
    helper = (
        f'!f() {{ test "$1" = get && echo username=x-access-token && echo "password=${TOKEN_NAME}"; }}; f'
    )
    options = [
        # An empty value drops the helpers of this machine, which would store the token.
        *("-c", "credential.helper="),
        *("-c", f"credential.https://github.com.helper={helper}"),
        *("-c", "url.https://github.com/.insteadOf=git@github.com:"),
        *("-c", "url.https://github.com/.insteadOf=ssh://git@github.com/"),
    ]
    return options, {TOKEN_NAME: envfile.read_env_value(TOKEN_NAME) or "", "GIT_ASKPASS": ""}


def push(repo: pathlib.Path, plan: Plan) -> None:
    """Push the branch of the plan and let it follow the remote branch.

    Raises:
        Error: If the remote refuses, for example because it has commits that are missing here.
    """
    options, environment = authentication(plan)
    refspec = f"refs/heads/{plan.branch}:refs/heads/{plan.branch}"
    result = _git(repo, *options, "push", "--set-upstream", plan.remote, refspec, environment=environment)
    if result.returncode:
        raise Error(f"The push failed: {result.stderr.decode(errors='replace').strip()}")


def main(argv: Sequence[str] | None = None) -> int:
    """Show the plan and, with --approved, push."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python3 -m scripts.publish")
    parser.add_argument("--remote", default="origin")
    parser.add_argument("--approved", action="store_true", help="The user has approved this push.")
    args = parser.parse_args(argv)
    try:
        plan = prepare(REPO_ROOT, args.remote)
        for name, value in dataclasses.asdict(plan).items():
            print(f"{name}: {value}")
        if not args.approved:
            print("Nothing was pushed. Add --approved once the user has approved this plan.")
            return 0
        push(REPO_ROOT, plan)
    except Error as e:
        logger.error("%s", e)
        return 1
    print(f"Pushed {plan.commits} commit(s) to {plan.address} ({plan.branch}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
