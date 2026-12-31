"""Health check of every optimizer step, applied before the step can damage the weights.

Imports torch and transformers, so import this module only when training starts.
"""

from __future__ import annotations

import datetime
import functools
import json
import logging
import math
import pathlib
import time
from collections.abc import Callable, Mapping
from typing import Any

import torch
import transformers

from trainer import gate, safety

logger = logging.getLogger(__name__)

# The FP16 loss scale starts at 2**16 and halves on every overflow, so it reaches 1 after 16.
MAX_SKIPPED_STEPS = 16


# After lowering the rate once did not help, the restart also halves it again.
RESTART_FACTOR = 0.25


class Error(Exception):
    """Raised when the run cannot learn, or cannot go on without damage."""


class Diverged(Exception):
    """Raised when the weights are damaged and training has to go back to healthy ones."""


def _count_supervised_tokens(inputs: Mapping[str, Any]) -> int:
    labels = inputs.get("labels")
    # The label at position 0 is never predicted.
    return int(labels[..., 1:].ne(-100).sum()) if labels is not None else 0


def _scale_learning_rate(optimizer: Any, scheduler: Any, factor: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] *= factor
    # The schedule computes every later rate from these base values, and saves them in checkpoints.
    schedule = getattr(scheduler, "scheduler", scheduler)
    schedule.base_lrs = [rate * factor for rate in schedule.base_lrs]
    # The Trainer logs this list, which would otherwise show the old rate for one more step.
    schedule._last_lr = [group["lr"] for group in optimizer.param_groups]


class HealthCheck(transformers.TrainerCallback):
    """Trainer callback that judges each step after its gradients are known and before they are used.

    A step with a NaN loss or without supervised tokens is dropped, so weights and optimizer keep their
    last good state and no checkpoint has to be restored.

    Attributes:
        telemetry: Measurements of the first step of this run, or None until it has passed.
        interventions: What was changed during the run, and why.
        gate_request: Question for the orchestrator if the run stopped to ask one.
        last_checkpoint: Newest checkpoint written by this run.
        last_healthy_checkpoint: Newest checkpoint that was not saved during a loss spike.
        input_tokens: Tokens the model has read in this run, without padding.
    """

    def __init__(
        self,
        monitor: safety.SafetyMonitor,
        checkpoint_mode: str,
        resume_from: pathlib.Path | None = None,
        learning_rate_factor: float = 1.0,
        gate_approved: bool = False,
    ) -> None:
        """Prepare the check of one attempt.

        Args:
            monitor: Judges the steps; shared by all attempts of a run.
            checkpoint_mode: scratch, warm_start or resume.
            resume_from: Checkpoint that this attempt continues.
            learning_rate_factor: Factor for the learning rate of the configuration or the checkpoint.
            gate_approved: True when this attempt resumes after an explicit gate_decision.json approval.
        """
        self.telemetry: safety.StepTelemetry | None = None
        self.interventions: list[dict[str, Any]] = []
        self.gate_request: dict[str, Any] | None = None
        self.last_checkpoint: pathlib.Path | None = None
        self.last_healthy_checkpoint: pathlib.Path | None = None
        self.input_tokens = 0
        self._monitor = monitor
        self._checkpoint_mode = checkpoint_mode
        self._resume_from = resume_from
        self._learning_rate_factor = learning_rate_factor
        self._gate_approved = gate_approved
        self._last_telemetry: safety.StepTelemetry | None = None
        self._interval_losses: list[float] = []
        self._telemetry_write_warned = False
        self._skipped_steps = 0
        self._reset_step()

    def _append_telemetry(
        self, output_dir: pathlib.Path, telemetry: safety.StepTelemetry, event: str = "step"
    ) -> None:
        """Append one structured convergence telemetry record to <output_dir>/telemetry.jsonl."""
        record = {
            "ts": datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds"),
            "event": event,
            "step": telemetry.step,
            "loss": round(telemetry.loss, 6) if math.isfinite(telemetry.loss) else str(telemetry.loss),
            "ema_loss": round(self._monitor.ema_loss, 6) if self._monitor.ema_loss is not None else None,
            "pre_clip_grad_norm": (
                round(telemetry.pre_clip_grad_norm, 6)
                if math.isfinite(telemetry.pre_clip_grad_norm)
                else str(telemetry.pre_clip_grad_norm)
            ),
            "ema_grad_norm": (
                round(self._monitor.ema_grad_norm, 6) if self._monitor.ema_grad_norm is not None else None
            ),
            "supervised_tokens": telemetry.supervised_tokens,
            "lr": telemetry.learning_rate,
            "cumulative_lr_factor": round(self._monitor.cumulative_lr_factor, 6),
            "lr_reductions": self._monitor.lr_reductions,
            "convergence_state": self._monitor.convergence_state,
            "peak_vram_mib": round(telemetry.peak_vram_mib, 1),
            "step_time_sec": round(telemetry.step_time_sec, 3),
            "interventions_count": len(self.interventions),
        }
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            with (output_dir / "telemetry.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as exc:
            if not self._telemetry_write_warned:
                logger.warning("Failed to append telemetry.jsonl in %s: %s", output_dir, exc)
                self._telemetry_write_warned = True

    def _reset_step(self) -> None:
        self._loss = 0.0
        self._supervised_tokens = 0
        self._gradient_norm = 0.0
        self._started_at = time.perf_counter()

    def attach(self, trainer: transformers.Trainer) -> None:
        """Register the callback and record the loss of every micro-batch and the gradient norm."""
        trainer.add_callback(self)
        # The logged loss cannot be used: by default the Trainer replaces NaN there with a finite number.
        trainer.training_step = self._observe(trainer.training_step)
        clip = trainer.accelerator.clip_grad_norm_

        @functools.wraps(clip)
        def observed_clip(*args: Any, **kwargs: Any) -> Any:
            norm = clip(*args, **kwargs)
            # Clipping returns the norm it measured before it clipped.
            self.record_gradient_norm(float(norm))
            return norm

        trainer.accelerator.clip_grad_norm_ = observed_clip

    def record_gradient_norm(self, norm: float) -> None:
        """Remember the norm of the gradients of the current step."""
        self._gradient_norm = norm

    def _observe(self, training_step: Callable[..., torch.Tensor]) -> Callable[..., torch.Tensor]:
        @functools.wraps(training_step)
        def observed(
            model: torch.nn.Module,
            inputs: dict[str, Any],
            num_items_in_batch: torch.Tensor | int | None = None,
        ) -> torch.Tensor:
            local_tokens = _count_supervised_tokens(inputs)
            mask = inputs.get("attention_mask")
            self.input_tokens += int(inputs["input_ids"].numel() if mask is None else mask.sum())
            loss = training_step(model, inputs, num_items_in_batch)
            self._loss += float(loss)
            if num_items_in_batch is None:
                self._supervised_tokens += local_tokens
            else:
                # Already covers all micro-batches of the step, on all processes.
                self._supervised_tokens = int(torch.as_tensor(num_items_in_batch).max())
            return loss

        return observed

    def on_train_begin(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Verify that a resumed run really continues, and apply a changed learning rate."""
        if self._checkpoint_mode == "resume":
            # The Trainer ignores missing state files.
            if state.global_step == 0:
                raise Error(
                    "checkpoint.mode='resume' but training starts at step 0; trainer_state.json was not loaded"
                )
            if not kwargs["optimizer"].state:
                raise Error("checkpoint.mode='resume' but the checkpoint has no optimizer state to restore")
            self._restore_health()
        if self._gate_approved:
            self._monitor.acknowledge_gate_approval()
        if self._learning_rate_factor != 1.0:
            _scale_learning_rate(kwargs["optimizer"], kwargs["lr_scheduler"], self._learning_rate_factor)

    def _restore_health(self) -> None:
        self.last_healthy_checkpoint = self._resume_from
        path = self._resume_from / safety.HEALTH_FILE if self._resume_from else None
        if path is None or not path.exists():
            return
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not saved["healthy"]:
            earlier = saved["last_healthy_checkpoint"]
            self.last_healthy_checkpoint = pathlib.Path(earlier) if earlier else None
        if self._monitor.ema_loss is None:
            self._monitor.restore(saved["monitor"])

    def on_step_begin(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Start measuring a step."""
        self._reset_step()

    def on_pre_optimizer_step(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Judge the step while its gradients can still be dropped."""
        if args.fp16 and not math.isfinite(self._gradient_norm):
            # An overflow is normal here; the gradient scaler skips the step and lowers its scale.
            self._skipped_steps += 1
            if self._skipped_steps > MAX_SKIPPED_STEPS:
                raise Error(f"FP16 overflow skipped {self._skipped_steps} steps in a row; use bfloat16")
            return
        self._skipped_steps = 0
        step_time = max(1e-6, time.perf_counter() - self._started_at)
        telemetry = safety.StepTelemetry(
            step=state.global_step + 1,
            loss=self._loss,
            pre_clip_grad_norm=self._gradient_norm,
            supervised_tokens=self._supervised_tokens,
            learning_rate=float(kwargs["optimizer"].param_groups[0]["lr"]),
            peak_vram_mib=torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0,
            step_time_sec=step_time,
            tokens_per_sec=self._supervised_tokens / step_time,
        )
        self._last_telemetry = telemetry
        if math.isfinite(telemetry.loss):
            self._interval_losses.append(telemetry.loss)
        output_dir = pathlib.Path(args.output_dir)
        if self.telemetry is None:
            logger.info("%s", telemetry.format_log_line())
            decision = self._monitor.check_first_step_health(telemetry)
            self._append_telemetry(output_dir, telemetry, event="first_step")
            if decision.action != "continue":
                raise Error(decision.reason)
            self.telemetry = telemetry
            return
        decision = self._monitor.evaluate_step(telemetry)
        if decision.action != "continue":
            self._apply(decision, telemetry, args, **kwargs)
            self._append_telemetry(output_dir, telemetry, event=decision.action)
        else:
            log_steps = int(getattr(state, "logging_steps", 0) or args.logging_steps)
            if log_steps > 0 and telemetry.step % log_steps == 0:
                self._append_telemetry(output_dir, telemetry, event="step")

    def _apply(
        self,
        decision: safety.RecoveryDecision,
        telemetry: safety.StepTelemetry,
        args: transformers.TrainingArguments,
        model: torch.nn.Module,
        optimizer: Any,
        lr_scheduler: Any,
        **_: Any,
    ) -> None:
        logger.warning("%s", telemetry.format_log_line())
        if decision.action in ("skip_step", "restore_checkpoint"):
            # Without gradients the optimizer changes nothing, so the state stays the last good one.
            model.zero_grad(set_to_none=True)
            applied = "dropped the update"
        elif decision.action == "adjust_plane1" and telemetry.learning_rate > 0:
            factor = decision.patch["learning_rate"] / telemetry.learning_rate
            _scale_learning_rate(optimizer, lr_scheduler, factor)
            applied = f"multiplied the learning rate by {factor:g}"
        elif decision.action == "escalate_plane2":
            model.zero_grad(set_to_none=True)
            applied = "stopped to ask the orchestrator"
            self.gate_request = self._question(decision, telemetry, pathlib.Path(args.output_dir))
        elif decision.action == "restart":
            raise Diverged(decision.reason)
        else:
            raise Error(decision.reason)
        logger.warning("Step %d: %s: %s", telemetry.step, applied, decision.reason)
        self.interventions.append({"step": telemetry.step, "applied": applied, "reason": decision.reason})

    def _question(
        self, decision: safety.RecoveryDecision, telemetry: safety.StepTelemetry, output_dir: pathlib.Path
    ) -> dict[str, Any]:
        """Return the request for gate_request.json, with the change that standalone mode would make."""
        go_back = bool(decision.patch.get("go_back", False))
        lr_collapsed = bool(decision.patch.get("lr_collapsed", False))
        checkpoint = self.last_healthy_checkpoint if go_back else output_dir / f"checkpoint-{telemetry.step}"
        proposed_factor = RESTART_FACTOR if go_back else (1.0 if lr_collapsed else 0.5)
        return {
            "step": telemetry.step,
            "reason": decision.reason,
            "convergence_state": self._monitor.convergence_state,
            "learning_rate": telemetry.learning_rate,
            "cumulative_lr_factor": self._monitor.cumulative_lr_factor,
            "lr_reductions": self._monitor.lr_reductions,
            "proposed_patch": {
                "learning_rate_factor": proposed_factor,
                "continue_from": str(checkpoint) if checkpoint else None,
            },
        }

    def on_step_end(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Save and stop if the orchestrator has to decide how to go on."""
        if self.gate_request is not None:
            control.should_save = True
            control.should_training_stop = True

    def on_save(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Remember where a restart can continue, and leave the health of the run in the checkpoint."""
        self.last_checkpoint = pathlib.Path(args.output_dir) / f"checkpoint-{state.global_step}"
        interval_mean = (
            sum(self._interval_losses) / len(self._interval_losses) if self._interval_losses else None
        )
        self._interval_losses.clear()
        if interval_mean is not None:
            state_label = self._monitor.record_checkpoint_loss(interval_mean)
            if state_label == "plateau":
                logger.warning(
                    "Checkpoint %d: convergence_state=plateau (interval_mean_loss=%.4f)",
                    state.global_step,
                    interval_mean,
                )
        if self._monitor.healthy:
            self.last_healthy_checkpoint = self.last_checkpoint
        earlier = self.last_healthy_checkpoint
        report = {
            "healthy": self._monitor.healthy,
            "convergence_state": self._monitor.convergence_state,
            "interval_mean_loss": round(interval_mean, 6) if interval_mean is not None else None,
            "cumulative_lr_factor": round(self._monitor.cumulative_lr_factor, 6),
            "lr_reductions": self._monitor.lr_reductions,
            "interventions_count": len(self.interventions),
            "last_healthy_checkpoint": str(earlier) if earlier else None,
            "monitor": self._monitor.state(),
        }
        safety.write_atomic_json(self.last_checkpoint / safety.HEALTH_FILE, report)
        if self._last_telemetry is not None:
            self._append_telemetry(pathlib.Path(args.output_dir), self._last_telemetry, event="checkpoint")
        # The change that was approved for this attempt is now part of a checkpoint.
        gate.close(pathlib.Path(args.output_dir))

    def on_train_end(
        self,
        args: transformers.TrainingArguments,
        state: transformers.TrainerState,
        control: transformers.TrainerControl,
        **kwargs: Any,
    ) -> None:
        """Refuse a result whose loss never came back after a spike."""
        if self.gate_request is None and self._last_telemetry is not None:
            decision = self._monitor.evaluate_end(self._last_telemetry)
            if decision.action != "continue":
                self._apply(decision, self._last_telemetry, args, **kwargs)
