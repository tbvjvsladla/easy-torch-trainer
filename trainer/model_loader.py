"""Architecture-agnostic Hugging Face model loader supporting CausalLM and VLM-wrapped LLMs.

Imports torch and transformers only when functions are called so CPU-only preflight stays lightweight.
"""

from __future__ import annotations

import pathlib
from typing import Any


def resolve_model_class(config: Any) -> Any:
    """Select AutoModelForCausalLM or AutoModelForImageTextToText for a loaded AutoConfig."""
    import transformers  # type: ignore[import-untyped]

    causal_cls = transformers.AutoModelForCausalLM
    if type(config) in getattr(causal_cls, "_model_mapping", {}):
        return causal_cls

    vlm_cls = getattr(transformers, "AutoModelForImageTextToText", None)
    if vlm_cls is not None and type(config) in getattr(vlm_cls, "_model_mapping", {}):
        return vlm_cls

    return causal_cls


def is_vlm_config(config: Any) -> bool:
    """Return True when config maps to AutoModelForImageTextToText rather than AutoModelForCausalLM."""
    import transformers  # type: ignore[import-untyped]

    vlm_cls = getattr(transformers, "AutoModelForImageTextToText", None)
    return vlm_cls is not None and resolve_model_class(config) is vlm_cls


def resolve_model_dtype(config: Any) -> Any:
    """Resolve model dtype from top-level config or nested text_config, defaulting to bfloat16."""
    import torch  # type: ignore[import-untyped]

    for candidate in (config, getattr(config, "text_config", None)):
        if candidate is None:
            continue
        for attr in ("dtype", "torch_dtype"):
            value = getattr(candidate, attr, None)
            if isinstance(value, torch.dtype):
                return value
            if isinstance(value, str) and hasattr(torch, value):
                resolved = getattr(torch, value)
                if isinstance(resolved, torch.dtype):
                    return resolved
    return torch.bfloat16


def load_model(model_dir: pathlib.Path | str, **kwargs: Any) -> Any:
    """Load a CausalLM or VLM-wrapped language model using its matching AutoModel class."""
    import transformers  # type: ignore[import-untyped]

    config = transformers.AutoConfig.from_pretrained(model_dir)
    model_cls = resolve_model_class(config)
    return model_cls.from_pretrained(model_dir, **kwargs)
