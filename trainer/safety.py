"""Deterministic Fast Safety Loop for training health, 2-plane recovery, and atomic checkpoints."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import tempfile
from collections.abc import Mapping
from typing import Any


# Health of the run at the time of a checkpoint, saved in the checkpoint folder.
HEALTH_FILE = "health.json"


@dataclasses.dataclass(frozen=True)
class StepTelemetry:
    """Per-step training and hardware telemetry snapshot.

    Attributes:
        step: Global optimizer step.
        loss: Scalar training loss value.
        pre_clip_grad_norm: True global gradient norm measured before clipping.
        supervised_tokens: Number of non-masked tokens contributing to loss.
        learning_rate: Active optimizer learning rate.
        peak_vram_mib: Peak allocated GPU memory in MiB.
        step_time_sec: Wall-clock duration of the step in seconds.
        tokens_per_sec: Throughput in effective tokens per second.
    """

    step: int
    loss: float
    pre_clip_grad_norm: float
    supervised_tokens: int
    learning_rate: float
    peak_vram_mib: float
    step_time_sec: float
    tokens_per_sec: float

    def format_log_line(self) -> str:
        """Render the canonical TRAIN_STEP log line for First-step health checks."""
        return (
            f"TRAIN_STEP step={self.step} loss={self.loss:.6f} "
            f"pre_clip_grad_norm={self.pre_clip_grad_norm:.6f} "
            f"supervised_tokens={self.supervised_tokens} "
            f"lr={self.learning_rate:.3e} "
            f"peak_vram_mib={self.peak_vram_mib:.1f} "
            f"tokens_per_sec={self.tokens_per_sec:.1f}"
        )


@dataclasses.dataclass(frozen=True)
class RecoveryDecision:
    """Bounded deterministic recovery action produced by SafetyMonitor.

    Attributes:
        action: One of continue | skip_step | restore_checkpoint | adjust_plane1 | escalate_plane2 |
            restart | abort.
        plane: Autonomy plane ("plane1" | "plane2" | "none").
        reason: Concise diagnostic explanation.
        patch: Proposed or applied parameter changes.
    """

    action: str
    plane: str
    reason: str
    patch: dict[str, Any]


class SafetyMonitor:
    """Deterministic Fast Safety Loop enforcing numerical health and 2-plane autonomy."""

    def __init__(
        self,
        autonomy_policy: str = "standalone",
        ema_alpha: float = 0.2,
        spike_factor: float = 2.0,
        min_abs_delta: float = 0.35,
        severe_abs_delta: float = 1.0,
        grad_norm_spike_factor: float = 2.5,
        max_consecutive_spikes: int = 3,
        max_nan_recoveries: int = 3,
        max_restarts: int = 3,
        max_lr_reductions: int = 3,
        min_lr_factor: float = 0.125,
        plateau_patience: int = 4,
        plateau_min_delta: float = 0.005,
    ) -> None:
        if autonomy_policy not in ("standalone", "orchestrated"):
            raise ValueError(f"Invalid autonomy_policy: {autonomy_policy!r}")
        self.autonomy_policy = autonomy_policy
        self._ema_alpha = ema_alpha
        self._spike_factor = spike_factor
        self._min_abs_delta = min_abs_delta
        self._severe_abs_delta = severe_abs_delta
        self._grad_norm_spike_factor = grad_norm_spike_factor
        self._max_consecutive_spikes = max_consecutive_spikes
        self._max_nan_recoveries = max_nan_recoveries
        self._ema_loss: float | None = None
        self._ema_grad_norm: float | None = None
        self._consecutive_spikes = 0
        self._nan_recoveries = 0
        self._max_restarts = max_restarts
        self._restarts = 0
        self._recovering_from_restart = False
        self._max_lr_reductions = max_lr_reductions
        self._min_lr_factor = min_lr_factor
        self._lr_reductions = 0
        self._cumulative_lr_factor = 1.0
        self._lr_collapsed = False
        self._plateau_patience = plateau_patience
        self._plateau_min_delta = plateau_min_delta
        self._best_checkpoint_loss: float | None = None
        self._plateau_count = 0
        # The learning rate was lowered after a spike, and the loss has not come back since.
        self._unresolved_spike = False

    @property
    def ema_loss(self) -> float | None:
        """Return the current exponential moving average of finite loss values."""
        return self._ema_loss

    @property
    def ema_grad_norm(self) -> float | None:
        """Return the current exponential moving average of finite pre-clip gradient norms."""
        return self._ema_grad_norm

    @property
    def lr_reductions(self) -> int:
        """Return how many times the monitor has reduced the learning rate."""
        return self._lr_reductions

    @property
    def cumulative_lr_factor(self) -> float:
        """Return the cumulative learning-rate multiplier applied by autonomous interventions."""
        return self._cumulative_lr_factor

    @property
    def convergence_state(self) -> str:
        """Classify current training trajectory: converging | plateau | spiking | diverging | lr_collapsed."""
        if self._lr_collapsed:
            return "lr_collapsed"
        if self._recovering_from_restart or self._unresolved_spike:
            return "diverging"
        if self._consecutive_spikes > 0:
            return "spiking"
        if self._plateau_count >= self._plateau_patience:
            return "plateau"
        return "converging"

    def record_checkpoint_loss(self, mean_loss: float) -> str:
        """Update checkpoint-level plateau tracking and return the current convergence state."""
        if math.isfinite(mean_loss):
            if self._best_checkpoint_loss is None or (
                self._best_checkpoint_loss - mean_loss >= self._plateau_min_delta
            ):
                self._best_checkpoint_loss = mean_loss
                self._plateau_count = 0
            else:
                self._plateau_count += 1
        return self.convergence_state

    def _is_composite_spike(self, telemetry: StepTelemetry) -> bool:
        """Require both meaningful loss jump and gradient-norm (or severe loss) confirmation."""
        if self._ema_loss is None:
            return False
        loss_threshold = max(self._ema_loss * self._spike_factor, self._ema_loss + self._min_abs_delta)
        if telemetry.loss <= loss_threshold:
            return False
        severe_loss = telemetry.loss > self._ema_loss + self._severe_abs_delta
        grad_spiked = (
            self._ema_grad_norm is not None
            and self._ema_grad_norm > 0
            and telemetry.pre_clip_grad_norm > self._ema_grad_norm * self._grad_norm_spike_factor
        )
        return grad_spiked or severe_loss

    def check_first_step_health(self, telemetry: StepTelemetry) -> RecoveryDecision:
        """Verify first effective optimizer step health contract."""
        if telemetry.supervised_tokens <= 0:
            return RecoveryDecision(
                action="abort",
                plane="none",
                reason="FIRST_STEP_ZERO_SUPERVISED_TOKENS: check chat_template and max_length truncation.",
                patch={},
            )
        if not math.isfinite(telemetry.loss) or not math.isfinite(telemetry.pre_clip_grad_norm):
            return RecoveryDecision(
                action="abort",
                plane="none",
                reason=(
                    f"FIRST_STEP_NONFINITE: loss={telemetry.loss}, "
                    f"pre_clip_grad_norm={telemetry.pre_clip_grad_norm}"
                ),
                patch={},
            )
        return self.evaluate_step(telemetry)

    def evaluate_step(self, telemetry: StepTelemetry) -> RecoveryDecision:
        """Inspect a training step and return a bounded deterministic recovery decision."""
        if telemetry.supervised_tokens <= 0:
            return RecoveryDecision(
                action="skip_step",
                plane="plane1",
                reason=f"Zero supervised tokens at step={telemetry.step}; skipping update.",
                patch={},
            )

        if not math.isfinite(telemetry.loss) or not math.isfinite(telemetry.pre_clip_grad_norm):
            self._nan_recoveries += 1
            if self._nan_recoveries > self._max_nan_recoveries:
                return RecoveryDecision(
                    action="abort",
                    plane="plane2",
                    reason=(
                        f"NONFINITE_RETRY_EXHAUSTED: {self._nan_recoveries} non-finite steps "
                        f"(limit={self._max_nan_recoveries})."
                    ),
                    patch={},
                )
            return RecoveryDecision(
                action="restore_checkpoint",
                plane="plane1",
                reason=(
                    f"Non-finite loss/grad_norm at step={telemetry.step} "
                    f"(recovery {self._nan_recoveries}/{self._max_nan_recoveries})."
                ),
                patch={"restore_last_good_checkpoint": True},
            )

        if self._ema_loss is None:
            self._ema_loss = telemetry.loss
            self._ema_grad_norm = telemetry.pre_clip_grad_norm
            self._consecutive_spikes = 0
            self._recovering_from_restart = False
            return RecoveryDecision(action="continue", plane="none", reason="ok", patch={})

        if self._is_composite_spike(telemetry):
            self._consecutive_spikes += 1
            if self._consecutive_spikes >= self._max_consecutive_spikes:
                return self._handle_lasting_spike(telemetry)
        else:
            self._consecutive_spikes = 0
            self._unresolved_spike = False
            self._recovering_from_restart = False
            self._ema_loss = self._ema_alpha * telemetry.loss + (1.0 - self._ema_alpha) * self._ema_loss
            if self._ema_grad_norm is None:
                self._ema_grad_norm = telemetry.pre_clip_grad_norm
            else:
                self._ema_grad_norm = (
                    self._ema_alpha * telemetry.pre_clip_grad_norm
                    + (1.0 - self._ema_alpha) * self._ema_grad_norm
                )

        return RecoveryDecision(action="continue", plane="none", reason="ok", patch={})

    def evaluate_end(self, telemetry: StepTelemetry) -> RecoveryDecision:
        """Judge the end of the training: weights whose loss never came back are not a result."""
        if self._unresolved_spike:
            return self._handle_lasting_spike(telemetry)
        return RecoveryDecision(action="continue", plane="none", reason="ok", patch={})

    def _handle_lasting_spike(self, telemetry: StepTelemetry) -> RecoveryDecision:
        """Lower the learning rate first; guard against LR collapse; roll back if loss stays high."""
        go_back = self._unresolved_spike
        self._unresolved_spike = True
        self._consecutive_spikes = 0
        patch: dict[str, Any] = {"learning_rate": round(telemetry.learning_rate * 0.5, 10)}
        spike = (
            f"Sustained loss spike (loss={telemetry.loss:.4f}, ema={self._ema_loss:.4f}, "
            f"grad_norm={telemetry.pre_clip_grad_norm:.3f})"
        )
        if self.autonomy_policy == "orchestrated":
            return RecoveryDecision(
                action="escalate_plane2",
                plane="plane2",
                reason=f"{spike}; orchestrated mode requires gate approval for LR change.",
                patch=patch | {"go_back": go_back},
            )
        if not go_back:
            next_factor = self._cumulative_lr_factor * 0.5
            if self._lr_reductions >= self._max_lr_reductions or next_factor < self._min_lr_factor:
                self._lr_collapsed = True
                return RecoveryDecision(
                    action="escalate_plane2",
                    plane="plane2",
                    reason=(
                        f"LR_COLLAPSE_GUARD: {spike}; cumulative LR reductions reached "
                        f"{self._lr_reductions}/{self._max_lr_reductions} "
                        f"(next_factor={next_factor:.4g} < floor {self._min_lr_factor:g}). "
                        "Stopping at a safe checkpoint for human/orchestrator review."
                    ),
                    patch=patch | {"go_back": False, "lr_collapsed": True},
                )
            self._lr_reductions += 1
            self._cumulative_lr_factor = next_factor
            return RecoveryDecision(
                action="adjust_plane1",
                plane="plane2",
                reason=(
                    f"{spike}; standalone policy lowers LR by 0.5x "
                    f"({self._lr_reductions}/{self._max_lr_reductions}, "
                    f"cumulative_factor={self._cumulative_lr_factor:.4g})."
                ),
                patch=patch,
            )
        self._restarts += 1
        self._recovering_from_restart = True
        if self._restarts > self._max_restarts:
            return RecoveryDecision(
                action="abort",
                plane="plane2",
                reason=f"DIVERGED: {spike} after {self._max_restarts} restarts with a lower learning rate.",
                patch={},
            )
        if self._lr_reductions >= self._max_lr_reductions:
            self._lr_collapsed = True
            return RecoveryDecision(
                action="escalate_plane2",
                plane="plane2",
                reason=(
                    f"LR_COLLAPSE_GUARD: {spike}; rollback restart blocked after "
                    f"{self._lr_reductions}/{self._max_lr_reductions} LR reductions "
                    f"(cumulative_factor={self._cumulative_lr_factor:.4g}). "
                    "Stopping for human/orchestrator review."
                ),
                patch=patch | {"go_back": True, "lr_collapsed": True},
            )
        return RecoveryDecision(
            action="restart",
            plane="plane2",
            reason=f"{spike} although the LR was lowered (restart {self._restarts}/{self._max_restarts}).",
            patch=patch,
        )

    @property
    def healthy(self) -> bool:
        """Return whether the last steps had a normal loss, so that their weights are worth keeping."""
        return self._consecutive_spikes == 0 and not self._unresolved_spike and not self._lr_collapsed

    def start_again(self, keep_baseline: bool) -> None:
        """Forget the current spike; also forget the normal loss if training starts from the beginning."""
        self._consecutive_spikes = 0
        self._unresolved_spike = False
        if not keep_baseline:
            self._ema_loss = None
            self._ema_grad_norm = None

    def acknowledge_gate_approval(self) -> None:
        """Reset collapse/spike latch after a human or orchestrator approves resuming past a gate."""
        self._consecutive_spikes = 0
        self._unresolved_spike = False
        self._recovering_from_restart = False
        self._lr_collapsed = False
        self._lr_reductions = 0
        self._cumulative_lr_factor = 1.0

    def state(self) -> dict[str, Any]:
        """Return what a new process needs to go on judging the same run."""
        return {
            "baseline_loss": self._ema_loss,
            "ema_grad_norm": self._ema_grad_norm,
            "unresolved_spike": self._unresolved_spike,
            "recovering_from_restart": self._recovering_from_restart,
            "lr_reductions": self._lr_reductions,
            "cumulative_lr_factor": self._cumulative_lr_factor,
            "lr_collapsed": self._lr_collapsed,
            "best_checkpoint_loss": self._best_checkpoint_loss,
            "plateau_count": self._plateau_count,
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        """Take over the state of an earlier process."""
        self._ema_loss = state["baseline_loss"]
        self._ema_grad_norm = state.get("ema_grad_norm")
        self._unresolved_spike = bool(state["unresolved_spike"])
        self._recovering_from_restart = bool(state.get("recovering_from_restart", False))
        self._lr_reductions = int(state.get("lr_reductions", 0))
        self._cumulative_lr_factor = float(state.get("cumulative_lr_factor", 1.0))
        self._lr_collapsed = bool(state.get("lr_collapsed", False))
        self._best_checkpoint_loss = state.get("best_checkpoint_loss")
        self._plateau_count = int(state.get("plateau_count", 0))

    def handle_cuda_oom(
        self,
        per_device_train_batch_size: int,
        gradient_accumulation_steps: int,
        gradient_checkpointing: bool,
    ) -> RecoveryDecision:
        """Compute a Plane-1 semantics-preserving OOM recovery patch."""
        if not gradient_checkpointing:
            return RecoveryDecision(
                action="adjust_plane1",
                plane="plane1",
                reason="CUDA OOM: enabling gradient_checkpointing(use_reentrant=False).",
                patch={"gradient_checkpointing": True, "use_reentrant": False},
            )
        if per_device_train_batch_size > 1:
            new_micro = max(1, per_device_train_batch_size // 2)
            scale = per_device_train_batch_size // new_micro
            new_accum = gradient_accumulation_steps * scale
            return RecoveryDecision(
                action="adjust_plane1",
                plane="plane1",
                reason=(
                    f"CUDA OOM: halving micro-batch ({per_device_train_batch_size}->{new_micro}) "
                    f"and scaling grad_accum ({gradient_accumulation_steps}->{new_accum}) "
                    "to preserve effective batch size."
                ),
                patch={
                    "per_device_train_batch_size": new_micro,
                    "gradient_accumulation_steps": new_accum,
                },
            )
        return RecoveryDecision(
            action="escalate_plane2",
            plane="plane2",
            reason=(
                "CUDA OOM at micro_batch_size=1 with gradient_checkpointing=True; "
                "requires semantics-changing adjustment (max_length, QLoRA, or FSDP2)."
            ),
            patch={},
        )


def find_checkpoints(folder: pathlib.Path, healthy_only: bool = False) -> dict[int, pathlib.Path]:
    """Return complete checkpoints by step.

    Args:
        folder: Output folder of a run.
        healthy_only: Leave out checkpoints that were saved during a loss spike.
    """
    found = {}
    # The Trainer writes trainer_state.json last, so a checkpoint without it is half-written.
    for state in folder.glob("checkpoint-*/trainer_state.json"):
        health = state.with_name(HEALTH_FILE)
        if healthy_only and health.exists():
            if not json.loads(health.read_text(encoding="utf-8"))["healthy"]:
                continue
        found[int(state.parent.name.rpartition("-")[2])] = state.parent
    return dict(sorted(found.items()))


def write_atomic_json(target_path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    """Atomically write a JSON manifest using same-directory temp file + rename."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
        delete=False,
    ) as tmp_file:
        json.dump(payload, tmp_file, ensure_ascii=False, indent=2)
        tmp_file.write("\n")
        tmp_path = pathlib.Path(tmp_file.name)
    tmp_path.replace(target_path)
