"""Question that a run leaves for the orchestrator, and the answer that lets it go on.

The runner writes gate_request.json to the output folder and stops. The orchestrator answers with
gate_decision.json beside it: {"step": <step of the request>, "approved": true}. It may add
"learning_rate_factor" to replace the proposed one. Without a matching approval no run continues there.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from collections.abc import Mapping
from typing import Any

from trainer import safety

REQUEST = "gate_request.json"
DECISION = "gate_decision.json"


class Pending(Exception):
    """Raised when a question is not answered yet, or not in a usable way."""


@dataclasses.dataclass(frozen=True)
class Approval:
    """Approved way to go on.

    Attributes:
        step: Step at which the run stopped to ask.
        reason: Why it asked.
        continue_from: Checkpoint to continue from, or None to start again from the beginning.
        learning_rate_factor: Factor for the learning rate stored in that checkpoint.
    """

    step: int
    reason: str
    continue_from: str | None
    learning_rate_factor: float


def ask(output_dir: pathlib.Path, request: Mapping[str, Any]) -> None:
    """Write the question of a run that has stopped."""
    safety.write_atomic_json(output_dir / REQUEST, request)


def approval(output_dir: pathlib.Path) -> Approval | None:
    """Return the approved way to go on, or None if nothing was asked.

    Raises:
        Pending: If the question has no matching approval.
    """
    if not (output_dir / REQUEST).exists():
        return None
    request = json.loads((output_dir / REQUEST).read_text(encoding="utf-8"))
    answer = output_dir / DECISION
    decision = json.loads(answer.read_text(encoding="utf-8")) if answer.exists() else {}
    if decision.get("step") != request["step"] or decision.get("approved") is not True:
        raise Pending(
            f"The run waits for an approval ({request['reason']}). To accept the proposal in "
            f'{output_dir / REQUEST}, write {{"step": {request["step"]}, "approved": true}} to {answer}'
        )
    patch = request["proposed_patch"]
    factor = decision.get("learning_rate_factor", patch["learning_rate_factor"])
    if not isinstance(factor, int | float) or not 0 < factor <= 1:
        raise Pending(f"learning_rate_factor must be above 0 and at most 1, but {answer} has {factor!r}")
    return Approval(request["step"], request["reason"], patch.get("continue_from"), float(factor))


def close(output_dir: pathlib.Path) -> None:
    """Archive an answered question once a checkpoint contains its result; nothing happens without one."""
    request = output_dir / REQUEST
    if not request.exists():
        return
    step = json.loads(request.read_text(encoding="utf-8"))["step"]
    for path in (output_dir / DECISION, request):
        if path.exists():
            path.replace(path.with_name(f"{path.stem}.step-{step}.json"))
