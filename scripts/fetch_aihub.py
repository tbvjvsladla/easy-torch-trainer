#!/usr/bin/env python3
"""Load approved AI Hub (aihub.or.kr) files onto the NAS, unchanged, with a source record.

The request is the one AI Hub's own aihubshell v0.6 sends. That script is not used because
it reports success even after a cut transfer.
Here files go to a quarantine folder, must match the sizes AI Hub publishes to the byte,
and only then move next to existing data. SOURCE.yaml is written last, so a dataset folder
without it was never loaded completely.

Run from the repository root; without --approved it only shows the plan:
    python3 -m scripts.fetch_aihub --datasetkey N [--filekey A,B] \
        --use "..." --processing "..." [--approved]
"""

from __future__ import annotations

import argparse
import collections
import datetime
import http.client
import pathlib
import re
import shutil
import sys
import tarfile
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any

import yaml

from scripts import aihub_catalog
from trainer import envfile, preflight

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_NODE_MANIFEST = REPO_ROOT / "output" / "single" / "manifest.yaml"

DOWNLOAD_URL = "https://api.aihub.or.kr/down/0.6"
SOCKET_TIMEOUT_SECONDS = 120
# AI Hub advises keeping two to three times the download size free.
FREE_SPACE_FACTOR = 3
INCOMING_NAME = ".incoming"
RECORD_NAME = "SOURCE.yaml"
_PART_NAME = re.compile(r"(.+)\.part(\d+)")

OPEN_DATA_CLASS = "DATACLDETAIL001"
TERMS_URL = "https://www.aihub.or.kr/intrcn/guid/usagepolicy.do"
# Paraphrased from TERMS_URL; read the page again before changing the date.
OPEN_DATA_TERMS = {
    "basis": "AI Hub 공통 이용정책",
    "policy_url": TERMS_URL,
    "checked_at": "2026-12-30",
    "summary": [
        "인공지능 학습용으로만 쓴다.",
        "한국지능정보사회진흥원(NIA)의 사업 결과임을 밝힌다. 2차적 저작물에도 밝힌다.",
        "승인받지 않은 다른 법인, 단체, 개인에게 열람하게 하거나 제공, 양도, 대여, 판매하지 않는다.",
        "국외 반출은 수행기관 및 NIA와 별도 합의가 필요하다.",
        "데이터셋 판매 등 상업적 이용은 수행기관과 별도 협의가 필요하다.",
        "개인정보를 발견하면 AI Hub에 신고하고 받은 데이터를 삭제한다. 재식별을 시도하지 않는다.",
    ],
}
UNCONFIRMED_TERMS = {
    "basis": "미확인",
    "policy_url": TERMS_URL,
    "note": "AI Hub 개방데이터가 아니므로 제공 기관의 이용 조건을 상세 페이지에서 확인해야 한다.",
}


class Error(Exception):
    """Raised when a download is refused or its result cannot be trusted."""


def _select_files(dataset: aihub_catalog.Dataset, filekeys: Sequence[str]) -> list[aihub_catalog.DatasetFile]:
    if not dataset.files:
        raise Error(f"AI Hub offers no files to download for dataset {dataset.number}")
    by_key = {file.filekey: file for file in dataset.files}
    unknown = [key for key in filekeys if key not in by_key]
    if unknown:
        raise Error(f"Dataset {dataset.number} has no such filekey: {', '.join(unknown)}")
    return [by_key[key] for key in filekeys] if filekeys else list(dataset.files)


def _read_record(dataset_dir: pathlib.Path) -> dict[str, Any] | None:
    path = dataset_dir / RECORD_NAME
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.is_file() else None


def _refuse_loaded_files(
    record: Mapping[str, Any] | None, files: Sequence[aihub_catalog.DatasetFile]
) -> None:
    downloads = record["downloads"] if record else []
    loaded = {file["filekey"] for download in downloads for file in download["files"]}
    repeated = [file.filekey for file in files if file.filekey in loaded]
    if repeated:
        raise Error(f"Already loaded, see {RECORD_NAME}: filekey {', '.join(repeated)}")


def _receive(url: str, api_key: str, incoming: pathlib.Path) -> None:
    """Unpack the archive that AI Hub streams, without storing the archive itself."""
    request = urllib.request.Request(url, headers={"apikey": api_key})
    try:
        with urllib.request.urlopen(request, timeout=SOCKET_TIMEOUT_SECONDS) as response:
            incoming.mkdir(parents=True, exist_ok=True)
            received = 0
            with tarfile.open(fileobj=response, mode="r|") as archive:
                for member in archive:
                    archive.extract(member, incoming, set_attrs=False, filter="data")
                    received += member.size
                    print(f"  {aihub_catalog.format_size(received)} received: {member.name}", flush=True)
    except urllib.error.HTTPError as e:
        message = " ".join(e.read(2000).decode("utf-8", errors="replace").split())
        raise Error(f"AI Hub refused the download with HTTP status {e.code}: {message}") from e
    except tarfile.TarError as e:
        raise Error(f"Transfer was cut or the reply is not an archive ({e}). Files stay in {incoming}") from e
    except (OSError, http.client.HTTPException) as e:
        raise Error(f"Transfer failed ({e}). Files stay in {incoming}") from e


def _merge_parts(incoming: pathlib.Path) -> None:
    """Join NAME.part0, NAME.part1073741824, ... into NAME."""
    groups: dict[pathlib.Path, list[tuple[int, pathlib.Path]]] = collections.defaultdict(list)
    for path in incoming.rglob("*"):
        match = _PART_NAME.fullmatch(path.name)
        if match and path.is_file():
            groups[path.with_name(match.group(1))].append((int(match.group(2)), path))
    for target, numbered_parts in groups.items():
        if target.exists():
            raise Error(f"Both {target} and parts of it were received; files stay in {incoming}")
        first, *rest = [path for _, path in sorted(numbered_parts)]
        first.rename(target)
        with target.open("ab") as merged:
            for part in rest:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, merged, length=1024**2)
                part.unlink()


def _match_files(
    incoming: pathlib.Path, expected: Sequence[aihub_catalog.DatasetFile]
) -> dict[str, pathlib.Path]:
    """Map each expected filekey to the received file with the same name and exact size."""

    def identity(name: str, size: int) -> tuple[str, int]:
        # AI Hub lists "a. b.zip" but sends "a._b.zip"; the exact size keeps this comparison safe.
        return re.sub(r"[\W_]+", "_", unicodedata.normalize("NFC", name)), size

    received = collections.defaultdict(list)
    for path in sorted(incoming.rglob("*")):
        if path.is_file():
            received[identity(path.name, path.stat().st_size)].append(path)
    matched, missing = {}, []
    for file in expected:
        candidates = received[identity(file.name, file.size)]
        if candidates:
            matched[file.filekey] = candidates.pop(0)
        else:
            missing.append(f"{file.name} ({file.size} bytes)")
    if missing:
        raise Error(f"Missing or wrong size: {', '.join(missing)}. Files stay in {incoming}")
    unexpected = [path.name for paths in received.values() for path in paths]
    if unexpected:
        raise Error(f"Files that were not requested: {', '.join(unexpected)}. Files stay in {incoming}")
    return matched


def _promote(incoming: pathlib.Path, dataset_dir: pathlib.Path) -> None:
    moves = {
        path: dataset_dir / path.relative_to(incoming)
        for path in sorted(incoming.rglob("*"))
        if path.is_file()
    }
    conflicts = [str(target) for target in moves.values() if target.exists()]
    if conflicts:
        raise Error(f"Not overwriting existing files: {', '.join(conflicts)}. New files stay in {incoming}")
    for source, target in moves.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    shutil.rmtree(incoming)


def _write_record(dataset_dir: pathlib.Path, record: Mapping[str, Any]) -> None:
    text = "# AI Hub 출처 기록. 이 폴더의 원본은 수정하지 않는다.\n" + yaml.safe_dump(
        record, allow_unicode=True, sort_keys=False, width=10_000
    )
    partial = dataset_dir / f"{RECORD_NAME}.partial"
    partial.write_text(text, encoding="utf-8")
    partial.replace(dataset_dir / RECORD_NAME)


def _terms(dataset: aihub_catalog.Dataset) -> dict[str, Any]:
    return OPEN_DATA_TERMS if dataset.class_code == OPEN_DATA_CLASS else UNCONFIRMED_TERMS


def load_files(
    dataset: aihub_catalog.Dataset,
    files: Sequence[aihub_catalog.DatasetFile],
    dataset_dir: pathlib.Path,
    api_key: str,
    guide: Mapping[str, str],
) -> None:
    """Download files, verify them, move them into dataset_dir and record where they came from.

    Args:
        dataset: Description of the dataset the files belong to.
        files: Files to load.
        dataset_dir: Folder that holds this dataset only.
        api_key: AI Hub API key.
        guide: Recommended use and needed processing, stored in the record as given.

    Raises:
        Error: If this download, or an earlier one still in quarantine, is incomplete.
    """
    incoming = dataset_dir / INCOMING_NAME
    if incoming.is_dir() and any(incoming.iterdir()):
        print(f"Checking files that an earlier download left in {incoming}")
    else:
        wanted = "all" if len(files) == len(dataset.files) else ",".join(file.filekey for file in files)
        _receive(f"{DOWNLOAD_URL}/{dataset.number}.do?fileSn={wanted}", api_key, incoming)
        _merge_parts(incoming)
    paths = {
        filekey: str(path.relative_to(incoming)) for filekey, path in _match_files(incoming, files).items()
    }
    _promote(incoming, dataset_dir)

    record = _read_record(dataset_dir) or {
        "dataset": {"number": dataset.number, "name": dataset.name, "url": dataset.url},
        "terms": _terms(dataset),
        "downloads": [],
    }
    record["downloads"].append(
        {
            "received_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            **guide,
            "files": [
                {"filekey": file.filekey, "path": paths[file.filekey], "bytes": file.size} for file in files
            ],
        }
    )
    _write_record(dataset_dir, record)


def _resolve_dest_root(args: argparse.Namespace) -> pathlib.Path:
    if args.dest_root:
        root = pathlib.Path(args.dest_root)
    else:
        manifest = preflight.load_config_file(pathlib.Path(args.node_manifest))
        ds_source = str(manifest.get("dataset_source", "")).strip()
        if ds_source == "custom":
            raw_root = str(manifest.get("custom_dataset_path", "")).strip()
        elif ds_source == "nas":
            raw_root = str(manifest.get("nas_dataset_path", "")).strip()
        else:
            raw_root = str(manifest.get("nas_dataset_path") or manifest.get("custom_dataset_path") or "").strip()
        if not raw_root:
            raise Error(
                f"Dataset root path is empty in {args.node_manifest} (dataset_source={ds_source!r}); "
                "set nas_dataset_path/custom_dataset_path or pass --dest-root."
            )
        root = pathlib.Path(raw_root)
    if not root.is_dir():
        raise Error(f"Destination folder does not exist (is the path mounted/created?): {root}")
    return root.resolve()


def _run(args: argparse.Namespace) -> None:
    if args.approved and not (args.use and args.processing):
        raise Error("--approved needs --use and --processing; both go into the source record")
    dataset_dir = _resolve_dest_root(args) / f"aihub_{args.datasetkey}"
    dataset = aihub_catalog.load_dataset(args.datasetkey)
    filekeys = dict.fromkeys(key for key in args.filekey.split(",") if key)
    files = _select_files(dataset, list(filekeys))
    _refuse_loaded_files(_read_record(dataset_dir), files)

    total = sum(file.size for file in files)
    free = shutil.disk_usage(dataset_dir.parent).free
    size = aihub_catalog.format_size
    print(f"Dataset {dataset.number}: {dataset.name}\n{dataset.url}")
    for file in files:
        print(f"  {file.filekey} | {size(file.size)} | {file.path}")
    print(f"Selected: {len(files)} of {len(dataset.files)} file(s), {size(total)}")
    print(f"Destination: {dataset_dir}")
    print(f"Free space: {size(free)}, wanted {size(FREE_SPACE_FACTOR * total)}")
    print(f"Terms: {_terms(dataset)['basis']}, {TERMS_URL}")

    if free < FREE_SPACE_FACTOR * total:
        raise Error(f"Not enough free space: {size(free)} free, {size(FREE_SPACE_FACTOR * total)} wanted")
    if not args.approved:
        print("Nothing downloaded. Get the user's approval for this plan, then rerun with --approved.")
        return
    api_key = envfile.read_env_value("AIHUB_APIKEY")
    if not api_key:
        raise Error("AIHUB_APIKEY is missing; add it to envs/.env")
    guide = {"recommended_use": args.use, "needed_processing": args.processing}
    load_files(dataset, files, dataset_dir, api_key, guide)
    print(f"Loaded {len(files)} file(s); every size matches. Source record: {dataset_dir / RECORD_NAME}")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for scripts.fetch_aihub."""
    parser = argparse.ArgumentParser(
        prog="python3 -m scripts.fetch_aihub",
        description="Show a plan for loading AI Hub files onto the NAS; run it with --approved.",
    )
    parser.add_argument("--datasetkey", type=aihub_catalog.dataset_number, required=True)
    parser.add_argument("--filekey", default="", help="Comma-separated file numbers (default: all files).")
    parser.add_argument("--use", default="", help="Recommended training use, for the source record.")
    parser.add_argument("--processing", default="", help="Processing needed before training, for the record.")
    parser.add_argument("--dest-root", default=None, help="Default: nas_dataset_path of the node manifest.")
    parser.add_argument("--node-manifest", default=str(DEFAULT_NODE_MANIFEST))
    parser.add_argument("--approved", action="store_true", help="The user approved this exact download.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line and return its exit code."""
    args = build_parser().parse_args(argv)
    try:
        _run(args)
    except (Error, aihub_catalog.Error, preflight.Error, yaml.YAMLError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
