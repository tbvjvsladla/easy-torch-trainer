#!/usr/bin/env python3
"""Run every step of a training task in the order of rules/workflow.md and keep the evidence in one file.

  python3 -m scripts.pipeline --config output/<run_id>/run.yaml --validation <validation.jsonl>

The same command continues a run that failed or was interrupted: steps that passed are not repeated, and
training goes on from its last checkpoint. The record is output/<run_id>/pipeline.json; it keeps earlier
attempts of a step and their logs.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import fcntl
import hashlib
import json
import logging
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import yaml

from scripts import container, hw_watchdog
from trainer import gate, safety

logger = logging.getLogger(__name__)

STEPS = ("preflight", "fit", "evaluate_base", "train", "resume", "export", "evaluate")
FIT_STEPS = 3
# Status of a run that stopped to ask the orchestrator.
WAITING = "waiting_for_gate"
# Two runs on a GPU are not bit-identical; compare common-step mean with relative + absolute floor
# so low-loss logging_steps=1 runs do not false-fail on tiny BF16 micro-step jitter.
RESUME_LOSS_TOLERANCE = 0.02
RESUME_LOSS_ABS_TOLERANCE = 0.01

# Runs one step: (name, command, stdout file, stderr file) -> exit code.
Execute = Callable[[str, Sequence[str], pathlib.Path, pathlib.Path], int]


class Error(Exception):
    """Raised when the pipeline must not start."""


@dataclasses.dataclass(frozen=True)
class Plan:
    """Everything that defines a run. Paths in it are relative to root.

    Attributes:
        root: Repository root, where all commands run.
        config_path: Run configuration.
        validation_path: Validation records that were not trained on.
        manifest_path: Node manifest.
        manifest: Parsed node manifest.
        image_id: Id of the training image, or "native".
        base_model_id: Hugging Face id of the base model, for the model card.
        num_answers: How many answers the evaluations generate.
        base_report: Earlier evaluation of the same base model on the same data, to be reused.
    """

    root: pathlib.Path
    config_path: pathlib.Path
    validation_path: pathlib.Path
    manifest_path: pathlib.Path
    manifest: Mapping[str, Any]
    image_id: str
    base_model_id: str | None = None
    num_answers: int = 100
    base_report: pathlib.Path | None = None

    @property
    def config(self) -> dict[str, Any]:
        """Return the parsed run configuration."""
        return yaml.safe_load((self.root / self.config_path).read_text(encoding="utf-8"))


def _sha256(*paths: pathlib.Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        with path.open("rb") as f:
            while block := f.read(1 << 20):
                digest.update(block)
    return digest.hexdigest()


def code_files() -> list[pathlib.Path]:
    """Return the files that decide how a run behaves; the record holds their hash."""
    repo = container.REPO_ROOT
    launcher = [repo / "scripts/container.py", repo / "scripts/pipeline.py"]
    return sorted([*(repo / "trainer").glob("*.py"), *(repo / "docker").iterdir(), *launcher])


def _record_path(plan: Plan) -> pathlib.Path:
    return plan.root / "output" / str(plan.config["run_id"]) / "pipeline.json"


def _output_dir(plan: Plan) -> pathlib.Path:
    return pathlib.Path(plan.config["training"]["output_dir"])


def _work_dir(plan: Plan) -> pathlib.Path:
    return pathlib.Path("temp") / str(plan.config["run_id"])


def _derive_config(plan: Plan, name: str, data: str | None, **training: Any) -> pathlib.Path:
    config = plan.config
    config["run_id"] = f"{config['run_id']}-{name}"
    config["tracking"] = {"report_to": "none"}
    config["data"]["path"] = data or config["data"]["path"]
    config["training"] |= training | {"output_dir": str(_work_dir(plan) / name)}
    path = _work_dir(plan) / f"{name}.yaml"
    (plan.root / path).parent.mkdir(parents=True, exist_ok=True)
    (plan.root / path).write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path


def _prepare_fit(plan: Plan) -> pathlib.Path:
    """Write a configuration that trains a few steps on the longest records, the worst case for memory."""
    training = plan.config["training"]
    batch = int(training["per_device_train_batch_size"]) * int(training["gradient_accumulation_steps"])
    lines = (plan.root / plan.config["data"]["path"]).read_text(encoding="utf-8").splitlines()
    data = _work_dir(plan) / "longest.jsonl"
    (plan.root / data).parent.mkdir(parents=True, exist_ok=True)
    longest = sorted(lines, key=len, reverse=True)[: batch * FIT_STEPS]
    (plan.root / data).write_text("".join(line + "\n" for line in longest), encoding="utf-8")
    return _derive_config(plan, "fit", str(data), max_steps=FIT_STEPS, logging_steps=1)


def _checkpoint_before_the_end(plan: Plan) -> pathlib.Path:
    folder = plan.root / _output_dir(plan)
    earlier = [
        path
        for step, path in safety.find_checkpoints(folder).items()
        if step < plan.config["training"]["max_steps"]
    ]
    if not earlier:
        raise Error(
            "No checkpoint before the last step, so resuming cannot be tested; lower training.save_steps"
        )
    return earlier[-1].relative_to(plan.root)


def _command(plan: Plan, name: str) -> list[str]:
    """Return the trainer.cli arguments of a step."""
    config = plan.config
    base = str(config["model"]["model_name_or_path"])
    run_id = str(config["run_id"])
    train = ["train", "--node-manifest", str(plan.manifest_path), "--config"]
    evaluate = ["evaluate", "--data", str(plan.validation_path), "--num-answers", str(plan.num_answers)]
    answers = pathlib.Path("output") / run_id
    if name == "preflight":
        manifest = ["--node-manifest", str(plan.manifest_path)]
        return ["preflight", "--config", str(plan.config_path), *manifest, "--validate-only", "--json"]
    if name == "fit":
        return [*train, str(_prepare_fit(plan))]
    if name == "train":
        checkpoints = safety.find_checkpoints(plan.root / _output_dir(plan), healthy_only=True)
        latest = [str(path.relative_to(plan.root)) for path in checkpoints.values()][-1:]
        return [*train, str(plan.config_path), *(["--resume", *latest] if latest else [])]
    if name == "resume":
        checkpoint = str(_checkpoint_before_the_end(plan))
        return [*train, str(_derive_config(plan, "resume", None)), "--resume", checkpoint]
    if name == "export":
        model_id = ["--base-model-id", plan.base_model_id] if plan.base_model_id else []
        adapter = str(_output_dir(plan) / "final")
        return ["export", "--base", base, "--adapter", adapter, "--output", f"models/{run_id}", *model_id]
    if name == "evaluate_base":
        return [*evaluate, "--model", base, "--answers", str(answers / "answers_base.jsonl")]
    model = f"models/{run_id}" if config["method"] == "lora" else str(_output_dir(plan) / "final")
    return [*evaluate, "--model", model, "--answers", str(answers / "answers.jsonl")]


def _losses(folder: pathlib.Path) -> dict[int, float]:
    state = json.loads((folder / "trainer_state.json").read_text(encoding="utf-8"))
    return {entry["step"]: entry["loss"] for entry in state["log_history"] if "loss" in entry}


def _compare_resumed(plan: Plan) -> tuple[dict[str, Any], str | None]:
    """Compare the mean loss over all common logged steps after the checkpoint."""
    start = int(_checkpoint_before_the_end(plan).name.rpartition("-")[2])
    folders = (plan.root / _output_dir(plan), plan.root / _work_dir(plan) / "resume")
    whole, resumed = (_losses(list(safety.find_checkpoints(folder).values())[-1]) for folder in folders)
    interval = int(plan.config["training"].get("logging_steps", 10))
    common = sorted(step for step in whole if step in resumed and step - interval >= start)
    if not common:
        return {}, "No loss was logged after the checkpoint; lower training.logging_steps or save_steps"
    step = common[-1]
    mean_whole = sum(whole[s] for s in common) / len(common)
    mean_resumed = sum(resumed[s] for s in common) / len(common)
    result = {
        "from_step": start,
        "step": step,
        "common_steps": len(common),
        "loss": whole[step],
        "resumed_loss": resumed[step],
        "mean_loss": mean_whole,
        "mean_resumed_loss": mean_resumed,
    }
    allowed = max(RESUME_LOSS_TOLERANCE * abs(mean_whole), RESUME_LOSS_ABS_TOLERANCE)
    if abs(mean_resumed - mean_whole) > allowed:
        return (
            result,
            f"Resumed training differs: mean loss {mean_resumed:.6f} instead of {mean_whole:.6f} "
            f"over {len(common)} step(s) after step {start}",
        )
    return result, None


def _judge(
    plan: Plan, name: str, stdout: pathlib.Path, record: Mapping[str, Any]
) -> tuple[dict[str, Any], str | None]:
    """Return the evidence of a step that ended without an error, and why it still fails, if it does."""
    if name == "resume":
        return _compare_resumed(plan)
    if name in ("fit", "train"):
        folder = _output_dir(plan) if name == "train" else _work_dir(plan) / "fit"
        result = json.loads((plan.root / folder / "run_summary.json").read_text(encoding="utf-8"))
        status = result["status"]
        return result, None if status == "completed" else f"Training ended with status {status!r}"
    result = json.loads(stdout.read_text(encoding="utf-8"))
    if name == "evaluate":
        base_loss = record["steps"]["evaluate_base"]["result"]["answer_loss"]
        if not result["answer_loss"] < base_loss:
            return (
                result,
                f"Training did not help: answer loss {result['answer_loss']}, base model {base_loss}",
            )
    return result, None


def _step_inputs(plan: Plan, name: str, training: Mapping[str, str]) -> dict[str, Any]:
    if not name.startswith("evaluate"):
        return dict(training)
    validation = {
        "validation_sha256": _sha256(plan.root / plan.validation_path),
        "num_answers": plan.num_answers,
    }
    return dict(training) | validation


def _load_record(plan: Plan, path: pathlib.Path, training: Mapping[str, str]) -> dict[str, Any]:
    record: dict[str, Any] = {"run_id": plan.config["run_id"], "status": "running", "inputs": {}, "steps": {}}
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
    if record["inputs"] != training and safety.find_checkpoints(plan.root / _output_dir(plan)):
        raise Error(
            f"{_output_dir(plan)} holds checkpoints from other inputs (configuration, data or image); "
            "use a new run_id and output_dir"
        )
    if record["inputs"] != training:
        record |= {"inputs": dict(training), "steps": {}}
    return record


def _reuse_base_report(plan: Plan) -> dict[str, Any] | None:
    if plan.base_report is None:
        return None
    result = json.loads((plan.root / plan.base_report).read_text(encoding="utf-8"))
    if result["model_dir"] != str(plan.config["model"]["model_name_or_path"]):
        raise Error(f"The base report belongs to another model: {result['model_dir']}")
    return {"status": "passed", "reused_from": str(plan.base_report), "result": result}


def _training_has_ended(plan: Plan) -> bool:
    """Return whether an earlier attempt trained to the end; the runner writes the summary last.

    That happens when only the pipeline died. Training again from the last checkpoint would add a step and
    replace the summary of the whole training.
    """
    summary = plan.root / _output_dir(plan) / "run_summary.json"
    return summary.exists() and json.loads(summary.read_text(encoding="utf-8"))["status"] == "completed"


@contextlib.contextmanager
def _only_pipeline(folder: pathlib.Path) -> Iterator[None]:
    """Hold the lock of a run; the system releases it when the process ends in any way."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "pipeline.lock").open("w", encoding="utf-8") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise Error(f"A pipeline of this run is already running: {folder}") from e
        yield


def _new_attempt(done: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    step: dict[str, Any] = {
        "status": "running",
        "started_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "code_sha256": _sha256(*code_files()),
        "inputs": dict(inputs),
    }
    if done:
        last = {key: value for key, value in done.items() if key != "earlier_attempts"}
        if last["status"] == "running":
            last["status"] = "interrupted"
        step["earlier_attempts"] = [*done.get("earlier_attempts", []), last]
    return step


def _attempt(
    plan: Plan, name: str, step: dict[str, Any], execute: Execute, record: Mapping[str, Any]
) -> str | None:
    """Execute a step, add its evidence to the step, and return why it failed, if it did."""
    number = len(step.get("earlier_attempts", [])) + 1
    stem = f"{plan.config['run_id']}.{name}" + (f".{number}" if number > 1 else "")
    stdout, stderr = (plan.root / "logs" / f"{stem}.{suffix}" for suffix in ("out", "err"))
    if name == "train" and _training_has_ended(plan):
        step["result_of_earlier_attempt"] = True
    else:
        step["command"] = ["python3", "-m", "trainer.cli", *_command(plan, name)]
        step["logs"] = [str(path.relative_to(plan.root)) for path in (stdout, stderr)]
        safety.write_atomic_json(_record_path(plan), record)
        start = time.monotonic()
        if name == "train":
            hw_log = plan.root / "output" / str(plan.config["run_id"]) / "hw_telemetry.jsonl"
            raw_out = pathlib.Path(str(plan.config["training"]["output_dir"]))
            disk_path = raw_out if raw_out.is_absolute() else plan.root / raw_out
            thresholds = hw_watchdog.Thresholds.from_manifest(plan.manifest)
            with hw_watchdog.run_in_background(hw_log, disk_path, thresholds):
                exit_code = execute(name, step["command"], stdout, stderr)
        else:
            exit_code = execute(name, step["command"], stdout, stderr)
        step["seconds"] = round(time.monotonic() - start, 1)
        if exit_code:
            return f"Exit code {exit_code}; see {step['logs'][0]} and {step['logs'][1]}"
    step["result"], failure = _judge(plan, name, stdout, record)
    return failure


def _require_answer(plan: Plan) -> None:
    """Stop before anything runs if the training waits for the orchestrator."""
    try:
        gate.approval(plan.root / _output_dir(plan))
    except gate.Pending as e:
        raise Error(str(e)) from e


def _run_steps(plan: Plan, execute: Execute, training: Mapping[str, str]) -> dict[str, Any]:
    path = _record_path(plan)
    record = _load_record(plan, path, training)
    base_step = _reuse_base_report(plan)
    (plan.root / "logs").mkdir(exist_ok=True)

    record["status"] = "running"
    for name in STEPS:
        if name == "export" and plan.config["method"] != "lora":
            record["steps"][name] = {"status": "not_applicable"}
            continue
        inputs = _step_inputs(plan, name, training)
        done = record["steps"].get(name, {})
        if done.get("status") == "passed" and done.get("inputs") == inputs:
            logger.info("%s: already passed", name)
            continue
        if name == "train":
            _require_answer(plan)
        step = record["steps"][name] = _new_attempt(done, inputs)
        if name == "evaluate_base" and base_step is not None:
            step |= base_step
            logger.info("%s: reused %s", name, plan.base_report)
            continue
        logger.info("%s: started", name)
        failure = _attempt(plan, name, step, execute, record)
        step["status"] = "failed" if failure else "passed"
        if failure:
            step["failure"] = failure
            if step.get("result", {}).get("status") == WAITING:
                step["status"] = WAITING
            record["status"] = step["status"]
            safety.write_atomic_json(path, record)
            logger.error("%s: %s: %s", name, step["status"], failure)
            return record
        safety.write_atomic_json(path, record)
        logger.info("%s: passed in %.0f s", name, step.get("seconds", 0))

    record["status"] = "passed"
    safety.write_atomic_json(path, record)
    # Only test outputs of this pipeline; their results are in the record.
    shutil.rmtree(plan.root / _work_dir(plan), ignore_errors=True)
    return record


def run(plan: Plan, execute: Execute) -> dict[str, Any]:
    """Run the steps that have not passed yet, and stop at the first one that fails.

    Args:
        plan: What to run.
        execute: Runs the command of one step.

    Returns:
        The record, as stored in output/<run_id>/pipeline.json.

    Raises:
        Error: If the node is not onboarded, if earlier results belong to other inputs, or if another
            pipeline of this run is active.
    """
    if not (plan.manifest.get("terraforming") or {}).get("complete"):
        raise Error("The node manifest does not record terraforming.complete: true")
    training = {
        "config_sha256": _sha256(plan.root / plan.config_path),
        "train_data_sha256": _sha256(plan.root / plan.config["data"]["path"]),
        "image_id": plan.image_id,
    }
    with _only_pipeline(_record_path(plan).parent):
        return _run_steps(plan, execute, training)


def container_executor(plan: Plan) -> Execute:
    """Return the function that runs a step in the training image, or directly on a node without Docker.

    A container outlives a killed pipeline, and two trainings must never write to one folder. The container
    is therefore named after the run and removed before and after each step.
    """
    tracked = (plan.config.get("tracking") or {}).get("report_to") == "wandb"
    in_docker = plan.manifest.get("build_method") == "docker"
    container_name = "easy-torch-trainer-" + re.sub(r"[^a-zA-Z0-9_.-]", "-", str(plan.config["run_id"]))

    def execute(name: str, command: Sequence[str], stdout: pathlib.Path, stderr: pathlib.Path) -> int:
        if in_docker:
            container.remove(container_name)
            network = tracked and name == "train"
            command = container.run_command(
                plan.manifest, plan.root, command, network=network, name=container_name
            )
        try:
            with stdout.open("w", encoding="utf-8") as out, stderr.open("w", encoding="utf-8") as err:
                return subprocess.run(command, check=False, cwd=plan.root, stdout=out, stderr=err).returncode
        finally:
            if in_docker:
                container.remove(container_name)

    return execute


def _exit_on_signal(signum: int, _: Any) -> None:
    raise SystemExit(128 + signum)


def _image_id(manifest: Mapping[str, Any]) -> str:
    if manifest.get("build_method") != "docker":
        return "native"
    command = ["docker", "image", "inspect", container.IMAGE, "--format", "{{.Id}}"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def main(argv: Sequence[str] | None = None) -> int:
    """Run or continue the pipeline of one run configuration."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(prog="python3 -m scripts.pipeline")
    parser.add_argument("--config", type=pathlib.Path, required=True, help="output/<run_id>/run.yaml")
    parser.add_argument(
        "--validation", type=pathlib.Path, required=True, help="JSONL that was not trained on."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=pathlib.Path("output/single/manifest.yaml"))
    parser.add_argument("--base-model-id", default=None, help="Hugging Face id of the base model.")
    parser.add_argument("--num-answers", type=int, default=100)
    parser.add_argument("--base-report", type=pathlib.Path, default=None, help="Reuse this base evaluation.")
    args = parser.parse_args(argv)
    manifest = yaml.safe_load((container.REPO_ROOT / args.manifest).read_text(encoding="utf-8"))
    plan = Plan(
        root=container.REPO_ROOT,
        config_path=args.config,
        validation_path=args.validation,
        manifest_path=args.manifest,
        manifest=manifest,
        image_id=_image_id(manifest),
        base_model_id=args.base_model_id,
        num_answers=args.num_answers,
        base_report=args.base_report,
    )
    # Leave through the cleanup of the running step, which stops its container.
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, _exit_on_signal)
    try:
        return 0 if run(plan, container_executor(plan))["status"] == "passed" else 1
    except Error as e:
        logger.error("%s", e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
