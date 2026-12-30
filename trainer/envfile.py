"""Lookup of secrets kept in the untracked envs/.env file."""

from __future__ import annotations

import os
import pathlib

DEFAULT_ENV_PATH = pathlib.Path(__file__).resolve().parent.parent / "envs" / ".env"


def _clean(value: str) -> str:
    # Values are often quoted in .env files, and `docker --env-file` keeps those quotes.
    return value.strip().strip("'\"")


def read_env_value(name: str) -> str | None:
    """Return one variable from the process environment, or else from envs/.env.

    Only the requested value is read, so one tool never receives another tool's secrets.

    Args:
        name: Variable name, such as WANDB_API_KEY.

    Returns:
        The value without surrounding quotes, or None if it is unset or empty.
    """
    value = _clean(os.environ.get(name, ""))
    if value:
        return value
    if not DEFAULT_ENV_PATH.is_file():
        return None
    for line in DEFAULT_ENV_PATH.read_text(encoding="utf-8").splitlines():
        key, separator, raw = line.strip().removeprefix("export ").partition("=")
        if separator and key.strip() == name:
            return _clean(raw) or None
    return None
