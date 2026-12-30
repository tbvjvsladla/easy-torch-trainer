"""Merge a LoRA adapter into its base model as a standard Hugging Face model folder.

Supports low-memory shard-by-shard FP32 streaming merge for standard LoRA adapters so 30B+ models
merge cleanly on 64 GB RAM hosts without loading the entire model in FP32 (~132 GB).

Imports torch, transformers and peft, so import this module only when it is needed.
"""

from __future__ import annotations

import json
import logging
import math
import pathlib
import shutil
from collections.abc import Mapping
from typing import Any

import peft
import safetensors
import safetensors.torch
import torch
import transformers

from trainer import model_loader

logger = logging.getLogger(__name__)

_WEIGHT_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "*.bin",
    "*.bin.index.json",
    "*.pt",
    "*.pth",
    "*.gguf",
)
_NOT_COPIED = (*_WEIGHT_PATTERNS, "README.md", ".*")
_EMBEDDING_KEYS = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
)

# Tensor name to its file, shape and data type.
_Tensors = dict[str, tuple[pathlib.Path, tuple[int, ...], str]]


class Error(Exception):
    """Raised when the merged model would not be a valid replacement for its base."""


def _tensors(folder: pathlib.Path) -> _Tensors:
    """Map each stored tensor name to its file, shape and data type."""
    found = {}
    for path in sorted(folder.glob("*.safetensors")):
        with safetensors.safe_open(path, framework="pt") as weights:
            for name in weights.keys():  # noqa: SIM118 - safe_open is not a mapping.
                view = weights.get_slice(name)
                found[name] = (path, tuple(view.get_shape()), view.get_dtype())
    if not found:
        raise Error(f"No safetensors weights in {folder=}")
    return found


def _load(path: pathlib.Path, name: str) -> torch.Tensor:
    with safetensors.safe_open(path, framework="pt") as weights:
        return weights.get_tensor(name)


def _omitted_copies(base_dir: pathlib.Path, base: _Tensors, model: _Tensors) -> list[str]:
    """Return the tensors that only the base stores and that repeat its shared input embedding.

    transformers does not store an output layer that shares the embedding, but some published models do.
    """
    config = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    tie_embeddings = bool(config.get("tie_word_embeddings")) or bool(
        isinstance(config.get("text_config"), dict) and config["text_config"].get("tie_word_embeddings")
    )
    embedding = next((key for key in _EMBEDDING_KEYS if key in base), None)
    if not tie_embeddings or embedding is None:
        return []
    missing = [name for name in sorted(base.keys() - model.keys()) if base[name][1:] == base[embedding][1:]]
    return [
        name
        for name in missing
        if torch.equal(_load(base[name][0], name), _load(base[embedding][0], embedding))
    ]


def check_layout(base_dir: pathlib.Path, model_dir: pathlib.Path) -> dict[str, Any]:
    """Verify that a fine-tuned folder stores the same tensors as its base, with new finite values.

    Args:
        base_dir: Original model folder.
        model_dir: Folder to verify.

    Returns:
        The number of stored tensors, the number that differ from the base, and the names of tensors that
        were left out because they only repeat the shared embedding.

    Raises:
        Error: If names, shapes or data types differ, a value is not finite, or nothing changed.
    """
    base, model = _tensors(base_dir), _tensors(model_dir)
    omitted = _omitted_copies(base_dir, base, model)
    names = (base.keys() | model.keys()) - set(omitted)
    different = sorted(name for name in names if base.get(name, (0,))[1:] != model.get(name, (0,))[1:])
    if different:
        raise Error(
            f"{len(different)} tensors differ from the base in name, shape or type, such as {different[:3]}"
        )
    changed = 0
    for name, (path, *_) in model.items():
        tensor = _load(path, name)
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise Error(f"Tensor has NaN or infinite values: {name=}")
        changed += not torch.equal(tensor, _load(base[name][0], name))
    if not changed:
        raise Error("Training had no effect: no weight changed compared with the base")
    return {"tensors": len(model), "changed_tensors": changed, "omitted_copies": omitted}


def _model_card(name: str, base_model_id: str | None) -> str:
    base = f"base_model: {base_model_id}\n" if base_model_id else ""
    return (
        f"---\nlibrary_name: transformers\npipeline_tag: text-generation\n{base}---\n\n# {name}\n\n"
        "LoRA fine-tuning merged into the base weights. The configuration, tokenizer and chat template are "
        "unchanged copies of the base model's files.\n"
    )


def _can_stream_merge(base_dir: pathlib.Path, adapter_dir: pathlib.Path, adapter_cfg: Mapping[str, Any]) -> bool:
    """Return True when shard-by-shard streaming FP32 LoRA merge can be used safely."""
    if adapter_cfg.get("peft_type", "LORA") != "LORA":
        return False
    if adapter_cfg.get("use_dora") or adapter_cfg.get("modules_to_save"):
        return False
    if not (adapter_dir / "adapter_model.safetensors").is_file():
        return False
    return bool(list(base_dir.glob("*.safetensors")))


def _strip_peft_prefix(key: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _load_lora_pairs(adapter_path: pathlib.Path) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Map each base weight tensor name (e.g. '...q_proj.weight') to its (lora_A, lora_B) tensors."""
    a_tensors: dict[str, torch.Tensor] = {}
    b_tensors: dict[str, torch.Tensor] = {}
    with safetensors.safe_open(adapter_path, framework="pt") as weights:
        for raw_key in weights.keys():  # noqa: SIM118 - safe_open is not a mapping.
            clean = _strip_peft_prefix(raw_key)
            for marker, bucket in ((".lora_A.weight", a_tensors), (".lora_A.default.weight", a_tensors),
                                   (".lora_B.weight", b_tensors), (".lora_B.default.weight", b_tensors)):
                if clean.endswith(marker):
                    target_weight = clean[: -len(marker)] + ".weight"
                    bucket[target_weight] = weights.get_tensor(raw_key)
                    break
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for target_weight, lora_a in a_tensors.items():
        if target_weight in b_tensors:
            pairs[target_weight] = (lora_a, b_tensors[target_weight])
    return pairs


def _streaming_lora_merge(
    base_dir: pathlib.Path,
    adapter_dir: pathlib.Path,
    partial_dir: pathlib.Path,
    adapter_cfg: Mapping[str, Any],
    dtype: torch.dtype,
) -> None:
    """Merge LoRA weights shard-by-shard in FP32 with bounded host RAM (~1 shard)."""
    rank = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / math.sqrt(rank) if adapter_cfg.get("use_rslora") else alpha / rank
    fan_in_fan_out = bool(adapter_cfg.get("fan_in_fan_out", False))

    pairs = _load_lora_pairs(adapter_dir / "adapter_model.safetensors")
    matched_targets: set[str] = set()
    partial_dir.mkdir(parents=True, exist_ok=True)

    shard_files = sorted(base_dir.glob("*.safetensors"))
    for shard_path in shard_files:
        merged_shard: dict[str, torch.Tensor] = {}
        metadata: dict[str, str] | None = None
        with safetensors.safe_open(shard_path, framework="pt") as weights:
            metadata = weights.metadata()
            for name in weights.keys():  # noqa: SIM118 - safe_open is not a mapping.
                tensor = weights.get_tensor(name)
                if name in pairs:
                    lora_a, lora_b = pairs[name]
                    delta = (lora_b.to(torch.float32) @ lora_a.to(torch.float32)) * scaling
                    if fan_in_fan_out:
                        delta = delta.T
                    merged_shard[name] = (tensor.to(torch.float32) + delta).to(dtype)
                    matched_targets.add(name)
                else:
                    merged_shard[name] = tensor
        safetensors.torch.save_file(merged_shard, str(partial_dir / shard_path.name), metadata=metadata)
        del merged_shard

    unmatched = sorted(set(pairs.keys()) - matched_targets)
    if unmatched:
        raise Error(
            f"LoRA adapter targets not found in base safetensors shards (sample: {unmatched[:3]})."
        )

    index_file = base_dir / "model.safetensors.index.json"
    if index_file.is_file():
        shutil.copy2(index_file, partial_dir / index_file.name)


def export_model(
    base_dir: pathlib.Path,
    adapter_dir: pathlib.Path,
    output_dir: pathlib.Path,
    base_model_id: str | None = None,
) -> dict[str, Any]:
    """Write base plus adapter as one model folder that needs no PEFT to load.

    Only the weights are new. Every other file is copied from the base, because the architecture is the
    same and transformers would rewrite the configuration in the format of its own version.

    Args:
        base_dir: Model folder the adapter was trained on; it is only read.
        adapter_dir: Folder with adapter_config.json, such as <training.output_dir>/final.
        output_dir: Folder to create.
        base_model_id: Hugging Face id of the base model for the model card.

    Returns:
        Summary with the output folder and the result of check_layout.

    Raises:
        Error: If a folder is not usable or the result fails check_layout.
    """
    if output_dir.exists():
        raise Error(f"Output folder already exists: {output_dir=}")
    adapter_cfg_path = adapter_dir / "adapter_config.json"
    if not adapter_cfg_path.is_file():
        raise Error(f"Not a LoRA adapter folder: {adapter_dir=}")

    config = transformers.AutoConfig.from_pretrained(base_dir)
    dtype = model_loader.resolve_model_dtype(config)
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))

    partial_dir = output_dir.with_name(output_dir.name + ".partial")
    shutil.rmtree(partial_dir, ignore_errors=True)

    if _can_stream_merge(base_dir, adapter_dir, adapter_cfg):
        logger.info("Using low-memory shard-by-shard FP32 streaming LoRA merge for %s", base_dir)
        _streaming_lora_merge(base_dir, adapter_dir, partial_dir, adapter_cfg, dtype)
    else:
        # Fallback for non-standard PEFT configs (DoRA, modules_to_save, non-safetensors).
        model = model_loader.load_model(base_dir, dtype=torch.float32)
        model = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload().to(dtype)
        model.save_pretrained(partial_dir)

    shutil.copytree(base_dir, partial_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*_NOT_COPIED))
    (partial_dir / "README.md").write_text(_model_card(output_dir.name, base_model_id), encoding="utf-8")
    layout = check_layout(base_dir, partial_dir)
    partial_dir.rename(output_dir)
    logger.info("Exported %s: %s", output_dir, layout)
    return {"model_dir": str(output_dir), "dtype": str(dtype), **layout}
