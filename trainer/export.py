"""Merge a LoRA adapter into its base model as a standard Hugging Face model folder.

Imports torch, transformers and peft, so import this module only when it is needed.
"""

from __future__ import annotations

import json
import logging
import pathlib
import shutil
from typing import Any

import peft
import safetensors
import torch
import transformers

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
    embedding = "model.embed_tokens.weight"
    if not config.get("tie_word_embeddings") or embedding not in base:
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
    if not (adapter_dir / "adapter_config.json").is_file():
        raise Error(f"Not a LoRA adapter folder: {adapter_dir=}")
    dtype = transformers.AutoConfig.from_pretrained(base_dir).dtype or torch.bfloat16
    # Merged in FP32, because adding a small update to BF16 weights would round part of it away.
    model = transformers.AutoModelForCausalLM.from_pretrained(base_dir, dtype=torch.float32)
    model = peft.PeftModel.from_pretrained(model, adapter_dir).merge_and_unload().to(dtype)

    partial_dir = output_dir.with_name(output_dir.name + ".partial")
    shutil.rmtree(partial_dir, ignore_errors=True)
    model.save_pretrained(partial_dir)
    shutil.copytree(base_dir, partial_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*_NOT_COPIED))
    (partial_dir / "README.md").write_text(_model_card(output_dir.name, base_model_id), encoding="utf-8")
    layout = check_layout(base_dir, partial_dir)
    partial_dir.rename(output_dir)
    logger.info("Exported %s: %s", output_dir, layout)
    return {"model_dir": str(output_dir), "dtype": str(dtype), **layout}
