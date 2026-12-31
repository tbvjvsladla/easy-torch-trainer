"""TRL SFTTrainer + PEFT LoRA unified runner with step health checks and length inspection."""

from __future__ import annotations

import dataclasses
import gc
import importlib.metadata
import importlib.util
import json
import logging
import math
import pathlib
import time
from collections.abc import Collection, Mapping
from typing import Any

from trainer import gate, model_loader, preflight, safety, tracking

logger = logging.getLogger(__name__)


def inspect_jsonl_lengths(
    jsonl_path: pathlib.Path,
    max_length: int = 2048,
) -> dict[str, Any]:
    """Audit character/word length distribution and approximate truncation rate of a JSONL file.

    Args:
        jsonl_path: Path to the JSONL dataset file.
        max_length: Configured sequence length limit (tokens; estimated at ~3 chars/token for Korean/mixed).

    Returns:
        Summary dictionary with sample count, p50/p90/p99 estimated token lengths, and truncation rate.
    """
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL dataset not found: {jsonl_path=}")

    est_tokens: list[int] = []
    empty_assistant = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            text_parts: list[str] = []
            if "messages" in record and isinstance(record["messages"], list):
                has_assistant = False
                for msg in record["messages"]:
                    content = str(msg.get("content", ""))
                    text_parts.append(content)
                    if msg.get("role") == "assistant" and content.strip():
                        has_assistant = True
                if not has_assistant:
                    empty_assistant += 1
            else:
                for key in ("prompt", "completion", "text", "instruction", "input", "output"):
                    if key in record and record[key]:
                        text_parts.append(str(record[key]))
            total_chars = sum(len(part) for part in text_parts)
            # Conservative ~2.5 chars/token estimate for Korean + legal terminology.
            est_tokens.append(max(1, int(total_chars / 2.5)))

    if not est_tokens:
        return {
            "path": str(jsonl_path),
            "num_samples": 0,
            "est_p50_tokens": 0,
            "est_p90_tokens": 0,
            "est_p99_tokens": 0,
            "est_truncation_rate": 0.0,
            "empty_assistant_samples": 0,
        }

    est_tokens.sort()
    count = len(est_tokens)
    truncated = sum(1 for tok in est_tokens if tok > max_length)
    return {
        "path": str(jsonl_path),
        "num_samples": count,
        "est_p50_tokens": est_tokens[int(0.50 * (count - 1))],
        "est_p90_tokens": est_tokens[int(0.90 * (count - 1))],
        "est_p99_tokens": est_tokens[int(0.99 * (count - 1))],
        "est_truncation_rate": round(truncated / count, 4),
        "empty_assistant_samples": empty_assistant,
    }


def select_loss_target(column_names: Collection[str], assistant_only_loss: bool) -> dict[str, bool]:
    """Return the SFTConfig option that applies data.assistant_only_loss to this dataset format.

    Args:
        column_names: Columns of the training dataset.
        assistant_only_loss: Train on the answers only, not on the questions and source texts.

    Raises:
        preflight.Error: If the format does not mark which part is the answer.
    """
    if "prompt" in column_names and "completion" in column_names:
        return {"completion_only_loss": assistant_only_loss}
    if assistant_only_loss and "messages" not in column_names:
        raise preflight.Error(
            "data.assistant_only_loss=true needs a 'messages' or 'prompt'/'completion' dataset, "
            f"but the columns are {sorted(column_names)}. Set it to false to train on the full text."
        )
    return {"assistant_only_loss": assistant_only_loss}


def _check_weights_source(run_cfg: Mapping[str, Any]) -> None:
    ckpt_cfg = run_cfg["checkpoint"]
    if ckpt_cfg.get("mode") != "warm_start":
        return
    load_path = pathlib.Path(str(ckpt_cfg["load_path"])).resolve()
    if load_path != pathlib.Path(str(run_cfg["model"]["model_name_or_path"])).resolve():
        raise preflight.Error(
            "checkpoint.mode='warm_start' would not start from checkpoint.load_path: this runner reads weights "
            f"only from model.model_name_or_path. Set both to the same folder ({load_path=})."
        )


def _peft_config(run_cfg: Mapping[str, Any]) -> Any:
    if run_cfg["method"] != "lora":
        return None
    import peft  # type: ignore[import-untyped]

    lora_cfg = run_cfg.get("lora") or {}
    return peft.LoraConfig(
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("lora_alpha", 32)),
        lora_dropout=float(lora_cfg.get("lora_dropout", 0.05)),
        target_modules=list(
            lora_cfg.get(
                "target_modules",
                ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            )
        ),
        task_type="CAUSAL_LM",
    )


def has_generation_tag(chat_template: str | None) -> bool:
    """Return True when a Jinja chat template marks assistant spans with {% generation %}."""
    return bool(chat_template and "{% generation" in chat_template)


def convert_messages_to_prompt_completion(dataset: Any, tokenizer: Any) -> Any:
    """Convert a 'messages' dataset into 'prompt'/'completion' pairs for completion_only_loss."""

    def _to_pair(record: Mapping[str, Any]) -> dict[str, str]:
        messages = record["messages"]
        options = {"tokenize": False, "enable_thinking": False}
        prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **options)
        whole = tokenizer.apply_chat_template(messages, **options)
        if not whole.startswith(prompt):
            raise preflight.Error(
                "Chat template lacks {% generation %} tags and does not render the answer directly "
                "after the prompt; provide a prompt/completion dataset or add {% generation %} tags."
            )
        return {"prompt": prompt, "completion": whole[len(prompt) :]}

    return dataset.map(_to_pair, remove_columns=list(dataset.column_names))


def _sft_config(
    run_cfg: Mapping[str, Any],
    memory_plan: Mapping[str, Any],
    options: Mapping[str, Any],
    use_model_init_kwargs: bool = True,
) -> Any:
    """Build trl.SFTConfig from the run manifest.

    Args:
        run_cfg: Validated run manifest dictionary.
        memory_plan: Micro-batch size, accumulation and gradient checkpointing, which recovery may change.
        options: Further SFTConfig arguments for the loss target and for tracking.
        use_model_init_kwargs: Pass model_init_kwargs (disabled when a pre-loaded model instance is given).
    """
    import torch  # type: ignore[import-untyped]
    import trl  # type: ignore[import-untyped]

    data_cfg = run_cfg["data"]
    train_cfg = run_cfg["training"]
    dtype_name = str(run_cfg["model"].get("dtype", "bfloat16"))
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    max_steps = int(train_cfg["max_steps"])
    extra: dict[str, Any] = {}
    if use_model_init_kwargs:
        extra["model_init_kwargs"] = {"dtype": dtype_map[dtype_name]}
    return trl.SFTConfig(
        output_dir=str(train_cfg["output_dir"]),
        learning_rate=float(train_cfg["learning_rate"]),
        # As a step count, because transformers removed the warmup_ratio argument.
        warmup_steps=math.ceil(max_steps * float(train_cfg.get("warmup_ratio", 0.03))),
        max_steps=max_steps,
        max_grad_norm=float(train_cfg.get("max_grad_norm", 1.0)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=int(train_cfg.get("logging_steps", 10)),
        save_steps=int(train_cfg.get("save_steps", 100)),
        bf16=(dtype_name == "bfloat16"),
        fp16=(dtype_name == "float16"),
        max_length=int(data_cfg.get("max_length", 2048)),
        packing=bool(data_cfg.get("packing", False)),
        seed=int(train_cfg.get("seed", 42)),
        **extra,
        **memory_plan,
        **options,
    )


def _count_dropped_samples(dataset: Any, trainer: Any, sft_args: Any) -> int:
    """Return how many samples TRL silently removed because max_length cuts off their whole answer."""
    if sft_args.packing:
        return 0
    dropped = len(dataset) - len(trainer.train_dataset)
    if dropped == len(dataset):
        raise preflight.Error(f"max_length={sft_args.max_length} cuts off the answer of every sample")
    if dropped:
        logger.warning(
            "%d of %d samples are not trained: max_length=%d cuts off their whole answer",
            dropped,
            len(dataset),
            sft_args.max_length,
        )
    return dropped


@dataclasses.dataclass(frozen=True)
class _Start:
    """Where an attempt starts, and the factor for the learning rate that is stored there."""

    mode: str
    checkpoint: pathlib.Path | None = None
    learning_rate_factor: float = 1.0

    @property
    def place(self) -> str:
        return self.checkpoint.name if self.checkpoint else "the beginning"


def _first_start(run_cfg: Mapping[str, Any], approval: gate.Approval | None) -> _Start:
    """Return the start that the configuration or, if the run had stopped to ask, the approval names."""
    ckpt_cfg = run_cfg["checkpoint"]
    mode = str(ckpt_cfg["mode"])
    if approval is None:
        return _Start(mode, pathlib.Path(str(ckpt_cfg["load_path"])) if mode == "resume" else None)
    if approval.continue_from is None:
        return _Start("scratch" if mode == "resume" else mode, None, approval.learning_rate_factor)
    return _Start("resume", pathlib.Path(approval.continue_from), approval.learning_rate_factor)


def _healthy_start(last: _Start, checkpoint: pathlib.Path | None, factor: float) -> _Start:
    """Return the start after a divergence: healthy weights with a lower learning rate."""
    if checkpoint is None or checkpoint == last.checkpoint:
        # Nothing healthy was saved since, so the stored rate does not contain the last factor yet.
        return dataclasses.replace(last, learning_rate_factor=last.learning_rate_factor * factor)
    return _Start("resume", checkpoint, factor)


def _environment() -> dict[str, str]:
    """Return the software and GPU that a result depends on."""
    import torch  # type: ignore[import-untyped]

    packages = ("transformers", "trl", "peft", "accelerate", "datasets")
    versions = {name: importlib.metadata.version(name) for name in packages if importlib.util.find_spec(name)}
    gpu = torch.cuda.get_device_name() if torch.cuda.is_available() else "none"
    return {"torch": torch.__version__, "cuda": str(torch.version.cuda), "gpu": gpu, **versions}


def run_sft_training(
    run_cfg: Mapping[str, Any],
    node_manifest: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute LoRA or Full SFT training using TRL SFTTrainer after mandatory preflight.

    If the GPU runs out of memory, the run goes on from its last checkpoint with a smaller micro-batch and
    more accumulation, which keeps the effective batch size. If the loss does not come back after a spike,
    it goes on from the last healthy checkpoint with a lower learning rate.

    Args:
        run_cfg: Validated run manifest dictionary.
        node_manifest: Optional node manifest dictionary.

    Returns:
        Summary dictionary with checkpoint path, metrics, and telemetry.

    Raises:
        preflight.Error: If the configuration or the dataset cannot be trained as asked.
        gate.Pending: If the run stopped to ask the orchestrator and has no approval.
        trainer.health.Error: If the first step is not healthy or later steps keep failing.
        torch.OutOfMemoryError: If memory is still too small with a micro-batch of 1.
    """
    pf_result = preflight.validate_run_config(run_cfg, node_manifest=node_manifest)
    if not pf_result.passed:
        raise preflight.Error("Preflight validation failed before launch: " + "; ".join(pf_result.errors))
    for warning in pf_result.warnings:
        logger.warning("%s", warning)

    _check_weights_source(run_cfg)
    output_dir = pathlib.Path(str(run_cfg["training"]["output_dir"]))
    approval = gate.approval(output_dir)

    import datasets  # type: ignore[import-untyped]
    import torch  # type: ignore[import-untyped]
    import transformers  # type: ignore[import-untyped]
    import trl  # type: ignore[import-untyped]

    from trainer import health

    tracking_args = tracking.configure(run_cfg)
    if tracking_args["report_to"] == "wandb":
        # Imported only to fail before the model loads when the package is missing.
        import wandb  # type: ignore[import-untyped]  # noqa: F401

    model_path = str(run_cfg["model"]["model_name_or_path"])
    data_cfg = run_cfg["data"]
    train_cfg = run_cfg["training"]
    ckpt_cfg = run_cfg["checkpoint"]
    dataset = datasets.load_dataset("json", data_files=str(data_cfg["path"]), split="train")
    assistant_only = bool(data_cfg.get("assistant_only_loss", True))

    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path)
    if (
        assistant_only
        and "messages" in dataset.column_names
        and not has_generation_tag(getattr(tokenizer, "chat_template", None))
    ):
        logger.warning(
            "Tokenizer chat_template lacks {%% generation %%} tags; converting 'messages' to "
            "'prompt'/'completion' with completion_only_loss=True."
        )
        dataset = convert_messages_to_prompt_completion(dataset, tokenizer)

    model_config = transformers.AutoConfig.from_pretrained(model_path)
    use_vlm_loader = model_loader.is_vlm_config(model_config)
    dtype_name = str(run_cfg["model"].get("dtype", "bfloat16"))
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }

    options = tracking_args | select_loss_target(dataset.column_names, assistant_only)
    output_dir.mkdir(parents=True, exist_ok=True)

    monitor = safety.SafetyMonitor(autonomy_policy=str(run_cfg.get("autonomy_policy", "standalone")))
    memory_plan: dict[str, Any] = {
        "per_device_train_batch_size": int(train_cfg["per_device_train_batch_size"]),
        "gradient_accumulation_steps": int(train_cfg["gradient_accumulation_steps"]),
        "gradient_checkpointing": bool(train_cfg.get("gradient_checkpointing", True)),
    }
    start = _first_start(run_cfg, approval)
    interventions: list[dict[str, Any]] = []
    if approval is not None:
        applied = (
            f"continued from {start.place} after approval, "
            f"learning rate multiplied by {start.learning_rate_factor:g}"
        )
        logger.warning("Step %d: %s", approval.step, applied)
        interventions.append({"step": approval.step, "applied": applied, "reason": approval.reason})
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()

    gate_approved = approval is not None
    while True:
        sft_args = _sft_config(run_cfg, memory_plan, options, use_model_init_kwargs=not use_vlm_loader)
        check = health.HealthCheck(
            monitor,
            start.mode,
            start.checkpoint,
            start.learning_rate_factor,
            gate_approved=gate_approved,
        )
        gate_approved = False
        trainer = None
        try:
            model_arg: Any = (
                model_loader.load_model(model_path, dtype=dtype_map[dtype_name])
                if use_vlm_loader
                else model_path
            )
            trainer = trl.SFTTrainer(
                model=model_arg,
                processing_class=tokenizer,
                args=sft_args,
                train_dataset=dataset,
                peft_config=_peft_config(run_cfg),
            )
            dropped_samples = _count_dropped_samples(dataset, trainer, sft_args)
            check.attach(trainer)
            resume_from = str(start.checkpoint) if start.checkpoint else None
            train_output = trainer.train(resume_from_checkpoint=resume_from)
            interventions += check.interventions
            break
        except torch.OutOfMemoryError:
            decision = monitor.handle_cuda_oom(**memory_plan)
            if decision.action != "adjust_plane1":
                logger.exception("%s", decision.reason)
                raise
            reason, applied = decision.reason, f"restarted with {decision.patch}"
            memory_plan |= {key: value for key, value in decision.patch.items() if key in memory_plan}
            if check.last_checkpoint is not None:
                start = _Start("resume", check.last_checkpoint)
        except health.Diverged as e:
            reason = str(e)
            start = _healthy_start(start, check.last_healthy_checkpoint, health.RESTART_FACTOR)
            applied = (
                f"restarted from {start.place} with the learning rate multiplied by "
                f"{start.learning_rate_factor:g}"
            )
            monitor.start_again(keep_baseline=start.checkpoint is not None)
        # Outside the handlers, because the exception keeps the tensors of the failed step alive.
        failed_step = trainer.state.global_step + 1 if trainer is not None else 0
        logger.warning("Step %d: %s: %s", failed_step, applied, reason)
        interventions += [
            *check.interventions,
            {"step": failed_step, "applied": applied, "reason": reason},
        ]
        del trainer, check
        gc.collect()
        torch.cuda.empty_cache()

    elapsed = max(1e-6, time.perf_counter() - start_time)
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024**2) if torch.cuda.is_available() else 0.0
    train_runtime = max(1e-6, float(train_output.metrics["train_runtime"]))
    first = check.telemetry.step if check.telemetry else 1
    steps = max(1, int(train_output.global_step) - first + 1)
    final_dir = output_dir / "final"
    if check.gate_request is None:
        trainer.save_model(str(final_dir))
    else:
        gate.ask(output_dir, check.gate_request)

    summary = {
        "run_id": run_cfg["run_id"],
        "status": "completed" if check.gate_request is None else "waiting_for_gate",
        "gate_request": check.gate_request,
        "method": str(run_cfg["method"]),
        "checkpoint_mode": ckpt_cfg["mode"],
        "restores_optimizer": bool(ckpt_cfg.get("restores_optimizer", False)),
        **memory_plan,
        "loaded_samples": len(dataset),
        "dropped_samples": dropped_samples,
        "first_step": dataclasses.asdict(check.telemetry) if check.telemetry else None,
        "interventions": interventions,
        "global_step": int(train_output.global_step),
        "training_loss": float(train_output.training_loss),
        "elapsed_sec": round(elapsed, 2),
        "mean_step_time_sec": round(train_runtime / steps, 3),
        "input_tokens": check.input_tokens,
        "input_tokens_per_sec": round(check.input_tokens / train_runtime, 1),
        "environment": _environment(),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "final_model_dir": str(final_dir) if check.gate_request is None else None,
    }
    safety.write_atomic_json(output_dir / "run_summary.json", summary)
    logger.info("Training ended: %s", summary)
    return summary
