"""CLI entrypoint for easy-torch-trainer (preflight, inspect, train, resume, export, evaluate)."""

from __future__ import annotations

import argparse
import json
import logging
import pathlib
import sys
from collections.abc import Sequence

from trainer import preflight, sft_runner


def _load_optional_manifest(manifest_arg: str | None) -> dict[str, object] | None:
    if not manifest_arg:
        return None
    return preflight.load_config_file(pathlib.Path(manifest_arg))


def _cmd_preflight(args: argparse.Namespace) -> int:
    run_cfg = preflight.load_config_file(pathlib.Path(args.config))
    node_manifest = _load_optional_manifest(args.node_manifest)
    result = preflight.validate_run_config(
        run_cfg,
        node_manifest=node_manifest,
        min_free_disk_gib=float(args.min_free_disk_gib),
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        status = "Preflight validation PASSED." if result.passed else "Preflight validation FAILED."
        print(status)
        for err in result.errors:
            print(f"  [ERROR] {err}")
        for warn in result.warnings:
            print(f"  [WARN]  {warn}")
    return 0 if result.passed else 1


def _cmd_inspect(args: argparse.Namespace) -> int:
    report = sft_runner.inspect_jsonl_lengths(
        pathlib.Path(args.dataset),
        max_length=int(args.max_length),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    run_cfg = preflight.load_config_file(pathlib.Path(args.config))
    node_manifest = _load_optional_manifest(args.node_manifest)
    if args.resume:
        run_cfg = dict(run_cfg)
        run_cfg["checkpoint"] = {
            "mode": "resume",
            "load_path": args.resume,
            "restores_optimizer": True,
        }
    summary = sft_runner.run_sft_training(run_cfg, node_manifest=node_manifest)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def _cmd_export(args: argparse.Namespace) -> int:
    from trainer import export  # Needs the training environment.

    report = export.export_model(args.base, args.adapter, args.output, base_model_id=args.base_model_id)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    from trainer import evaluate  # Needs the training environment.

    report = evaluate.evaluate_model(
        args.model, args.data, answers_path=args.answers, num_answers=args.num_answers if args.answers else 0
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for trainer.cli."""
    parser = argparse.ArgumentParser(prog="python3 -m trainer.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    pf = sub.add_parser("preflight", help="Run CPU-only validation before GPU allocation.")
    pf.add_argument("--config", required=True, help="Path to run manifest (JSON/YAML).")
    pf.add_argument("--node-manifest", default=None, help="Optional output/<topology>/manifest.yaml.")
    pf.add_argument("--validate-only", action="store_true", help="Explicit CPU-only validation flag.")
    pf.add_argument("--min-free-disk-gib", type=float, default=2.0)
    pf.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    insp = sub.add_parser("inspect", help="Audit JSONL dataset length and truncation rate.")
    insp.add_argument("--dataset", required=True, help="Path to JSONL file.")
    insp.add_argument("--max-length", type=int, default=2048)

    tr = sub.add_parser("train", help="Run LoRA or Full SFT training.")
    tr.add_argument("--config", required=True, help="Path to run manifest (JSON/YAML).")
    tr.add_argument("--node-manifest", default=None, help="Optional output/<topology>/manifest.yaml.")
    tr.add_argument("--resume", default=None, help="Checkpoint directory to resume from.")

    ex = sub.add_parser("export", help="Merge a LoRA adapter into a standard Hugging Face model folder.")
    ex.add_argument("--base", type=pathlib.Path, required=True, help="Base model folder (read only).")
    ex.add_argument("--adapter", type=pathlib.Path, required=True, help="Adapter folder, <output_dir>/final.")
    ex.add_argument("--output", type=pathlib.Path, required=True, help="Folder to create.")
    ex.add_argument("--base-model-id", default=None, help="Hugging Face id of the base, for the model card.")

    ev = sub.add_parser("evaluate", help="Check a model folder with transformers; prints numbers only.")
    ev.add_argument("--model", type=pathlib.Path, required=True, help="Complete model folder.")
    ev.add_argument("--data", type=pathlib.Path, required=True, help="Validation JSONL with 'messages'.")
    ev.add_argument(
        "--answers", type=pathlib.Path, default=None, help="Write generated answers to this file."
    )
    ev.add_argument("--num-answers", type=int, default=20)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI main function."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "preflight":
        return _cmd_preflight(args)
    if args.command == "inspect":
        return _cmd_inspect(args)
    if args.command == "train":
        return _cmd_train(args)
    if args.command == "export":
        return _cmd_export(args)
    if args.command == "evaluate":
        return _cmd_evaluate(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
