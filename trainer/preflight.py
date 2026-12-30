"""CPU-only --validate-only preflight checks before GPU allocation."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
from collections.abc import Mapping
from typing import Any

from trainer import envfile, tracking


class Error(Exception):
    """Raised when preflight configuration cannot be parsed."""


@dataclasses.dataclass(frozen=True)
class PreflightResult:
    """Structured result of a CPU-only preflight validation.

    Attributes:
        passed: True if zero blocking errors were found.
        errors: Blocking contract violations that must stop launch.
        warnings: Non-blocking advisories.
        effective_summary: Resolved key fields and provenance for audit logging.
    """

    passed: bool
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    effective_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Convert result into a JSON-serializable dictionary."""
        return {
            "passed": self.passed,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
            "effective_summary": self.effective_summary,
        }


def load_config_file(config_path: pathlib.Path) -> dict[str, Any]:
    """Load a JSON or YAML run configuration file."""
    if not config_path.is_file():
        raise Error(f"Run config file not found: {config_path=}")
    text = config_path.read_text(encoding="utf-8")
    if config_path.suffix.lower() == ".json":
        parsed = json.loads(text)
    else:
        try:
            import yaml  # type: ignore[import-untyped]
        except ImportError as exc:
            raise Error("PyYAML is required to load YAML configs; install pyyaml or use JSON.") from exc
        parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise Error(f"Config root must be a mapping: {config_path=}")
    return parsed


def _check_build_method_contract(
    run_cfg: Mapping[str, Any],
    node_manifest: Mapping[str, Any] | None,
    errors: list[str],
) -> str:
    requested = str(run_cfg.get("build_method", "native"))
    if node_manifest is None:
        return requested
    manifest_method = str(node_manifest.get("build_method", ""))
    docker_capable = bool(node_manifest.get("docker_capable", False))
    if (manifest_method == "native" or not docker_capable) and requested == "docker":
        errors.append(
            "BUILD_METHOD_LOCKED_NATIVE: manifest records native/non-docker host; "
            "docker execution path is fail-closed forbidden."
        )
    return requested


def _check_model_contract(
    model_cfg: Mapping[str, Any],
    errors: list[str],
    warnings: list[str],
) -> None:
    model_path_str = str(model_cfg.get("model_name_or_path", "")).strip()
    model_source = str(model_cfg.get("model_source", ""))
    allow_download = bool(model_cfg.get("allow_download", False))

    if not model_path_str:
        errors.append("model.model_name_or_path is required.")
        return
    if model_source not in ("managed", "ephemeral", "custom"):
        errors.append(f"Invalid model.model_source: {model_source!r}")
        return

    candidate_path = pathlib.Path(model_path_str)
    if model_source in ("managed", "custom"):
        if not candidate_path.exists():
            errors.append(
                f"MODEL_NOT_FOUND_NO_AUTO_DOWNLOAD: {model_source} model path does not exist "
                f"({model_path_str!r}). Unattended download is forbidden; acquire with user approval."
            )
    elif model_source == "ephemeral" and not candidate_path.exists() and not allow_download:
        errors.append(
            "UNATTENDED_DOWNLOAD_BLOCKED: ephemeral model is not present locally and "
            "model.allow_download is false. Obtain explicit user approval before downloading."
        )
    elif model_source == "ephemeral" and allow_download:
        warnings.append("Ephemeral model download explicitly enabled (allow_download=true).")


def _check_checkpoint_contract(
    ckpt_cfg: Mapping[str, Any],
    errors: list[str],
) -> tuple[str, bool]:
    mode = str(ckpt_cfg.get("mode", ""))
    load_path = ckpt_cfg.get("load_path")
    restores_optimizer = bool(ckpt_cfg.get("restores_optimizer", False))

    if mode not in ("scratch", "warm_start", "resume"):
        errors.append(f"Invalid checkpoint.mode: {mode!r} (expected scratch|warm_start|resume).")
        return mode, restores_optimizer

    if mode == "scratch":
        if load_path:
            errors.append("checkpoint.mode='scratch' requires checkpoint.load_path to be null.")
        if restores_optimizer:
            errors.append("checkpoint.mode='scratch' requires checkpoint.restores_optimizer=false.")
    elif mode == "warm_start":
        if not load_path or not pathlib.Path(str(load_path)).exists():
            errors.append(f"checkpoint.mode='warm_start' requires an existing load_path: {load_path=}")
        if restores_optimizer:
            errors.append("checkpoint.mode='warm_start' must keep restores_optimizer=false.")
    elif mode == "resume":
        if not load_path or not pathlib.Path(str(load_path)).exists():
            errors.append(f"checkpoint.mode='resume' requires an existing checkpoint directory: {load_path=}")
        if not restores_optimizer:
            errors.append("checkpoint.mode='resume' requires restores_optimizer=true.")

    return mode, restores_optimizer


def _check_tracking_contract(run_cfg: Mapping[str, Any], errors: list[str]) -> str:
    tracking_cfg = run_cfg.get("tracking")
    if tracking_cfg is not None and not isinstance(tracking_cfg, Mapping):
        errors.append("tracking section must be a mapping.")
        return ""
    target = tracking.report_target(run_cfg)
    if target not in tracking.REPORT_TARGETS:
        errors.append(
            f"Invalid tracking.report_to: {target!r} (expected {'|'.join(tracking.REPORT_TARGETS)})."
        )
    elif target == "wandb" and envfile.read_env_value("WANDB_API_KEY") is None:
        errors.append("WANDB_API_KEY_MISSING: tracking.report_to='wandb' needs WANDB_API_KEY in envs/.env.")
    return target


def validate_run_config(
    run_cfg: Mapping[str, Any],
    node_manifest: Mapping[str, Any] | None = None,
    min_free_disk_gib: float = 2.0,
) -> PreflightResult:
    """Validate a run configuration completely on CPU without touching GPU resources.

    Args:
        run_cfg: Parsed run manifest dictionary.
        node_manifest: Optional parsed output/<topology>/manifest.yaml dictionary.
        min_free_disk_gib: Minimum free disk space required under training.output_dir.

    Returns:
        PreflightResult with errors, warnings, and effective summary.
    """
    errors: list[str] = []
    warnings: list[str] = []

    for required_key in ("run_id", "method", "autonomy_policy", "model", "data", "training", "checkpoint"):
        if required_key not in run_cfg:
            errors.append(f"Missing required top-level key: {required_key!r}")

    method = str(run_cfg.get("method", ""))
    if method not in ("lora", "full_sft", "custom_recipe"):
        errors.append(f"Invalid method: {method!r}")

    autonomy_policy = str(run_cfg.get("autonomy_policy", ""))
    if autonomy_policy not in ("standalone", "orchestrated"):
        errors.append(f"Invalid autonomy_policy: {autonomy_policy!r}")

    build_method = _check_build_method_contract(run_cfg, node_manifest, errors)

    model_cfg = run_cfg.get("model")
    if isinstance(model_cfg, Mapping):
        _check_model_contract(model_cfg, errors, warnings)
    else:
        errors.append("model section must be a mapping.")

    data_cfg = run_cfg.get("data")
    if isinstance(data_cfg, Mapping):
        ds_source = str(data_cfg.get("dataset_source", ""))
        ds_path = str(data_cfg.get("path", "")).strip()
        if ds_source not in ("shared_nas", "staged_chunk", "local_full"):
            errors.append(f"Invalid data.dataset_source: {ds_source!r}")
        if not ds_path or not pathlib.Path(ds_path).exists():
            errors.append(f"Dataset path does not exist: {ds_path!r}")
        max_len = int(data_cfg.get("max_length", 2048))
        if max_len < 64:
            errors.append(f"data.max_length too small (< 64): {max_len=}")
    else:
        errors.append("data section must be a mapping.")

    training_cfg = run_cfg.get("training")
    output_dir_str = ""
    if isinstance(training_cfg, Mapping):
        output_dir_str = str(training_cfg.get("output_dir", "")).strip()
        if not output_dir_str:
            errors.append("training.output_dir is required.")
        else:
            probe_dir = pathlib.Path(output_dir_str).resolve()
            while not probe_dir.exists() and probe_dir != probe_dir.parent:
                probe_dir = probe_dir.parent
            free_gib = shutil.disk_usage(probe_dir).free / (1024**3)
            if free_gib < min_free_disk_gib:
                errors.append(
                    f"Insufficient free disk space under {probe_dir}: "
                    f"{free_gib:.2f} GiB < required {min_free_disk_gib:.2f} GiB."
                )
        batch_size = int(training_cfg.get("per_device_train_batch_size", 0))
        grad_accum = int(training_cfg.get("gradient_accumulation_steps", 0))
        lr = float(training_cfg.get("learning_rate", 0.0))
        if batch_size < 1 or grad_accum < 1:
            errors.append(f"Batch/accumulation must be >= 1: {batch_size=}, {grad_accum=}")
        if lr <= 0.0:
            errors.append(f"training.learning_rate must be > 0: {lr=}")
    else:
        errors.append("training section must be a mapping.")

    ckpt_cfg = run_cfg.get("checkpoint")
    ckpt_mode = ""
    restores_optimizer = False
    if isinstance(ckpt_cfg, Mapping):
        ckpt_mode, restores_optimizer = _check_checkpoint_contract(ckpt_cfg, errors)
    else:
        errors.append("checkpoint section must be a mapping.")

    if method == "lora" and not isinstance(run_cfg.get("lora"), Mapping):
        warnings.append("method='lora' without explicit lora section; defaults (r=16, alpha=32) will apply.")

    if (
        method == "full_sft"
        and isinstance(model_cfg, Mapping)
        and model_cfg.get("dtype", "bfloat16") == "bfloat16"
    ):
        warnings.append(
            "FULL_SFT_BF16_ROUNDING: the weights themselves are kept in BF16, so most updates at a usual "
            "learning rate round to nothing. Use method='lora', whose adapters stay in FP32."
        )

    report_to = _check_tracking_contract(run_cfg, errors)

    summary = {
        "run_id": run_cfg.get("run_id"),
        "method": method,
        "autonomy_policy": autonomy_policy,
        "build_method": build_method,
        "checkpoint_mode": ckpt_mode,
        "restores_optimizer": restores_optimizer,
        "output_dir": output_dir_str,
        "report_to": report_to,
    }
    return PreflightResult(
        passed=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        effective_summary=summary,
    )
