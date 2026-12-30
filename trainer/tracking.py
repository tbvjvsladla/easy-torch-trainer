"""Experiment tracking setup: sends metrics and run settings to W&B, and nothing else."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from trainer import envfile

REPORT_TARGETS = ("none", "wandb")
DEFAULT_PROJECT = "easy-torch-trainer"

# W&B uploads console output, git state, and host details unless told otherwise. Console
# output can contain training samples, so these always override the caller's environment.
_WANDB_UPLOAD_LIMITS = {
    "WANDB_CONSOLE": "off",
    "WANDB_DISABLE_CODE": "true",
    "WANDB_DISABLE_GIT": "true",
    "WANDB_HOST": "redacted",
    "WANDB_LOG_MODEL": "false",
    "WANDB_WATCH": "false",
    "WANDB_X_DISABLE_META": "true",
    "WANDB_X_SAVE_REQUIREMENTS": "false",
}


def report_target(run_cfg: Mapping[str, Any]) -> str:
    """Return the configured tracking.report_to value, which is 'none' when absent."""
    return str((run_cfg.get("tracking") or {}).get("report_to", "none"))


def configure(run_cfg: Mapping[str, Any]) -> dict[str, str]:
    """Prepare the process environment for tracking and return matching SFTConfig arguments.

    Args:
        run_cfg: Run manifest that already passed preflight.

    Returns:
        Keyword arguments for trl.SFTConfig.
    """
    if report_target(run_cfg) == "none":
        return {"report_to": "none"}

    tracking_cfg = run_cfg["tracking"]
    api_key = envfile.read_env_value("WANDB_API_KEY")
    if api_key:
        os.environ["WANDB_API_KEY"] = api_key
    os.environ["WANDB_PROJECT"] = str(tracking_cfg.get("project") or DEFAULT_PROJECT)
    if tracking_cfg.get("entity"):
        os.environ["WANDB_ENTITY"] = str(tracking_cfg["entity"])
    os.environ.update(_WANDB_UPLOAD_LIMITS)
    return {"report_to": "wandb", "run_name": str(run_cfg["run_id"])}
