"""Functional check of a Hugging Face model folder with transformers: answer loss and sample answers.

Imports torch and transformers, so import this module only when it is needed.
"""

from __future__ import annotations

import collections
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import transformers


class Error(Exception):
    """Raised when the model folder or the validation data cannot be used."""


def overlap(answer: str, reference: str) -> float:
    """Return the F1 score of the character pairs that two texts share, ignoring spaces."""
    pairs = []
    for text in (answer, reference):
        letters = "".join(text.split())
        pairs.append(collections.Counter(letters[i : i + 2] for i in range(len(letters) - 1)))
    shared = (pairs[0] & pairs[1]).total()
    return 2 * shared / (pairs[0].total() + pairs[1].total()) if shared else 0.0


def is_repeating(answer: str) -> bool:
    """Tell whether an answer is stuck in a loop: a third of its 20-letter pieces occur more than once."""
    pieces = [answer[i : i + 20] for i in range(len(answer) - 19)]
    return len(pieces) > 40 and len(set(pieces)) < len(pieces) * 2 / 3


def _load_model(model_dir: pathlib.Path) -> transformers.PreTrainedModel:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        model_dir, dtype="auto", output_loading_info=True
    )
    problems = {
        key: sorted(info[key]) for key in ("missing_keys", "unexpected_keys", "mismatched_keys") if info[key]
    }
    if problems:
        raise Error(f"Weights do not match the architecture in {model_dir}: {problems}")
    return model.to(device).eval()


def _encode(tokenizer: Any, messages: Sequence[Mapping[str, str]]) -> tuple[list[int], list[int]]:
    """Return the tokens of the prompt and of the answer that follows it."""
    options = {
        "tokenize": False,
        "enable_thinking": False,
    }  # Templates without a thinking mode ignore the option.
    prompt = tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, **options)
    whole = tokenizer.apply_chat_template(messages, **options)
    if not whole.startswith(prompt):
        raise Error("The chat template does not render the answer directly after the prompt")
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    return prompt_ids, tokenizer(whole[len(prompt) :], add_special_tokens=False)["input_ids"]


def _generate(
    model: Any, tokenizer: Any, prompts: Sequence[list[int]], max_new_tokens: int
) -> list[tuple[str, bool]]:
    """Return the greedy answer to each prompt and whether the model ended it by itself."""
    longest = max(map(len, prompts))
    padding = tokenizer.pad_token_id
    # Padding goes to the left, so that every answer starts directly after its prompt.
    inputs = torch.tensor([[padding] * (longest - len(p)) + p for p in prompts], device=model.device)
    mask = torch.tensor([[0] * (longest - len(p)) + [1] * len(p) for p in prompts], device=model.device)
    # Greedy decoding, so that two models can be compared; the sampling settings are cleared to avoid warnings.
    outputs = model.generate(
        inputs,
        attention_mask=mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=padding,
    )[:, longest:]
    return [
        (
            tokenizer.decode(output, skip_special_tokens=True).strip(),
            tokenizer.eos_token_id in output.tolist(),
        )
        for output in outputs
    ]


@torch.inference_mode()
def evaluate_model(
    model_dir: pathlib.Path,
    data_path: pathlib.Path,
    answers_path: pathlib.Path | None = None,
    num_answers: int = 0,
    max_new_tokens: int = 400,
    batch_size: int = 8,
) -> dict[str, Any]:
    """Measure how well a model predicts the reference answers and optionally write its own answers.

    Args:
        model_dir: Complete Hugging Face model folder.
        data_path: JSONL file whose records have "messages" ending with the reference answer.
        answers_path: File for the generated answers. They may quote the data, so they are never returned.
        num_answers: How many of the first records to answer.
        max_new_tokens: Length limit of a generated answer.
        batch_size: How many answers to generate at once.

    Returns:
        Numbers only: loss per answer token and, if answers were generated, their statistics.

    Raises:
        Error: If the weights do not match the architecture or the data does not fit the chat template.
    """
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    model = _load_model(model_dir)
    records = [
        json.loads(line)["messages"] for line in data_path.read_text(encoding="utf-8").splitlines() if line
    ]
    if not records:
        raise Error(f"No records in {data_path=}")

    loss_sum, token_count = 0.0, 0
    encoded = [_encode(tokenizer, messages) for messages in records]
    for prompt_ids, answer_ids in encoded:
        inputs = torch.tensor([prompt_ids + answer_ids], device=model.device)
        # Each position predicts the next token, so the last one is not needed.
        logits = model(inputs, logits_to_keep=len(answer_ids) + 1).logits[0, :-1].float()
        targets = inputs[0, len(prompt_ids) :]
        loss_sum += float(torch.nn.functional.cross_entropy(logits, targets, reduction="sum"))
        token_count += len(answer_ids)

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "samples": len(records),
        "answer_tokens": token_count,
        "answer_loss": round(loss_sum / token_count, 4),
    }
    if answers_path is None or num_answers < 1:
        return report

    prompts = [prompt_ids for prompt_ids, _ in encoded[:num_answers]]
    answers = []
    for start in range(0, len(prompts), batch_size):
        answers += _generate(model, tokenizer, prompts[start : start + batch_size], max_new_tokens)
    rows = [
        {"question": messages[-2]["content"], "reference": messages[-1]["content"], "answer": answer}
        for messages, (answer, _) in zip(records, answers, strict=False)
    ]
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    answers_path.write_text("".join(lines), encoding="utf-8")
    return report | {
        "generated": len(rows),
        "finished": sum(finished for _, finished in answers),
        "repeating": sum(is_repeating(row["answer"]) for row in rows),
        "mean_answer_chars": round(sum(len(row["answer"]) for row in rows) / len(rows)),
        "mean_reference_chars": round(sum(len(row["reference"]) for row in rows) / len(rows)),
        "mean_overlap": round(sum(overlap(row["answer"], row["reference"]) for row in rows) / len(rows), 4),
    }
