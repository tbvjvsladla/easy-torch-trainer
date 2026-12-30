#!/usr/bin/env python3
"""Static contract validator for easy-torch-trainer harness, skills, and schemas."""

from __future__ import annotations

import json
import pathlib
import sys

COMMON_SKILLS = (
    "wiki-desk",
    "progress-monitor",
    "terraforming_node",
    "aihub-dataset",
    "pytorch-train-core",
    "hf-sft-peft",
    "training-observe-recover",
)
OPTIONAL_SKILLS = (
    "modelopt-speculative-qat",
    "specforge-torchspec",
)


def validate_repo(repo_root: pathlib.Path) -> list[str]:
    """Validate harness entrypoints, skill symlinks, optional skill isolation, and schemas."""
    errors: list[str] = []

    required_files = (
        "AGENTS.md",
        "CLAUDE.md",
        "README.md",
        ".gitignore",
        "manifest.template.yaml",
        "skill-activation.yaml",
        "rules/workflow.md",
        "rules/docs.md",
        "rules/harness.md",
        "schemas/run_manifest.schema.json",
        "schemas/chunk_manifest.schema.json",
        "schemas/custom_recipe_contract.md",
        "envs/.env.example",
        "docker/Dockerfile",
        "docker/requirements.txt",
        "scripts/pipeline.py",
        "scripts/publish.py",
    )
    for rel in required_files:
        if not (repo_root / rel).is_file():
            errors.append(f"Missing required file: {rel}")

    claude_md = repo_root / "CLAUDE.md"
    if claude_md.is_file() and claude_md.read_text(encoding="utf-8").strip() != "@AGENTS.md":
        errors.append("CLAUDE.md must contain exactly '@AGENTS.md'.")

    for skill in COMMON_SKILLS + OPTIONAL_SKILLS:
        if not (repo_root / "skills" / skill / "SKILL.md").is_file():
            errors.append(f"Missing canonical SKILL.md for {skill}")

    resolved_root = repo_root.resolve()
    for adapter_dir_rel in (".agents/skills", ".claude/skills"):
        adapter_dir = repo_root / adapter_dir_rel
        if not adapter_dir.is_dir():
            errors.append(f"Missing adapter directory: {adapter_dir_rel}")
            continue

        for skill in COMMON_SKILLS:
            link_path = adapter_dir / skill
            if not link_path.is_symlink():
                errors.append(f"Common skill symlink missing: {adapter_dir_rel}/{skill}")
                continue
            target = link_path.resolve()
            if not str(target).startswith(str(resolved_root)):
                errors.append(f"Out-of-repo symlink forbidden: {adapter_dir_rel}/{skill} -> {target}")
            if target != (resolved_root / "skills" / skill):
                errors.append(f"Symlink target mismatch: {adapter_dir_rel}/{skill} -> {target}")

        for opt_skill in OPTIONAL_SKILLS:
            opt_link = adapter_dir / opt_skill
            if opt_link.exists() or opt_link.is_symlink():
                errors.append(f"Optional skill must not have global symlink: {adapter_dir_rel}/{opt_skill}")

    for schema_rel in ("schemas/run_manifest.schema.json", "schemas/chunk_manifest.schema.json"):
        schema_path = repo_root / schema_rel
        if schema_path.is_file():
            try:
                json.loads(schema_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"Invalid JSON schema {schema_rel}: {exc}")

    return errors


def main() -> int:
    """Run static contract validation and print PASS or FAIL."""
    repo_root = pathlib.Path(__file__).resolve().parent.parent
    errors = validate_repo(repo_root)
    if errors:
        print("FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1
    print(
        f"PASS: easy-torch-trainer harness, {len(COMMON_SKILLS)} common links, "
        f"{len(OPTIONAL_SKILLS)} optional skills isolated, schemas valid."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
