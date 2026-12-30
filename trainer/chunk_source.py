"""ChunkSource abstraction supporting shared NAS, staged chunks, and local full datasets."""

from __future__ import annotations

import abc
import dataclasses
import hashlib
import json
import pathlib
import shutil
from collections.abc import Iterator, Mapping
from typing import Any


class Error(Exception):
    """Base error for chunk source operations."""


@dataclasses.dataclass(frozen=True)
class ChunkSpec:
    """Immutable metadata for a single training data chunk.

    Attributes:
        chunk_id: Unique identifier for this chunk within a phase.
        uri: Filesystem path to the JSONL chunk file.
        sha256: Expected SHA-256 hex digest (or prefix of length >= 8).
        num_samples: Expected number of JSONL samples.
        gate_decision_id: Authorization decision ID required in orchestrated mode.
    """

    chunk_id: str
    uri: str
    sha256: str
    num_samples: int
    gate_decision_id: str | None = None


def compute_sha256(file_path: pathlib.Path) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def load_chunk_manifest(manifest_path: pathlib.Path) -> tuple[str, list[ChunkSpec]]:
    """Load and validate a chunk manifest JSON file.

    Args:
        manifest_path: Path to chunk_manifest.json.

    Returns:
        Tuple of (dataset_source, ordered list of ChunkSpec).

    Raises:
        Error: If the manifest is missing required keys or malformed.
    """
    if not manifest_path.is_file():
        raise Error(f"Chunk manifest not found: {manifest_path=}")
    with manifest_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise Error(f"Chunk manifest must be a JSON object: {manifest_path=}")
    dataset_source = raw.get("dataset_source")
    raw_chunks = raw.get("chunks")
    if dataset_source not in ("shared_nas", "staged_chunk", "local_full"):
        raise Error(f"Invalid dataset_source in manifest: {dataset_source=}")
    if not isinstance(raw_chunks, list) or not raw_chunks:
        raise Error(f"Chunk manifest must contain a non-empty chunks list: {manifest_path=}")

    specs: list[ChunkSpec] = []
    for entry in raw_chunks:
        if not isinstance(entry, dict):
            raise Error(f"Invalid chunk entry (expected object): {entry=}")
        for key in ("chunk_id", "uri", "sha256", "num_samples"):
            if key not in entry:
                raise Error(f"Missing required key {key!r} in chunk entry: {entry=}")
        specs.append(
            ChunkSpec(
                chunk_id=str(entry["chunk_id"]),
                uri=str(entry["uri"]),
                sha256=str(entry["sha256"]),
                num_samples=int(entry["num_samples"]),
                gate_decision_id=(
                    str(entry["gate_decision_id"]) if entry.get("gate_decision_id") is not None else None
                ),
            )
        )
    return str(dataset_source), specs


class ChunkSource(abc.ABC):
    """Abstract dataset chunk provider shared across standalone and orchestrated modes."""

    def __init__(self, chunks: list[ChunkSpec]) -> None:
        if not chunks:
            raise ValueError("ChunkSource requires at least one ChunkSpec.")
        self._chunks = list(chunks)
        self._chunk_index = 0
        self._sample_offset = 0

    @property
    def chunks(self) -> tuple[ChunkSpec, ...]:
        """Return immutable tuple of configured chunks."""
        return tuple(self._chunks)

    @abc.abstractmethod
    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        """Resolve a readable local path for the authorized chunk."""

    @abc.abstractmethod
    def on_chunk_gate_passed(self, chunk: ChunkSpec, decision_id: str) -> None:
        """Handle post-gate cleanup or bookkeeping after a chunk passes its gate."""

    def iter_chunk_records(
        self,
        chunk: ChunkSpec,
        gate_decision_id: str | None = None,
        verify_checksum: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield JSONL records from a single authorized chunk starting at sample_offset.

        Args:
            chunk: Target ChunkSpec to stream.
            gate_decision_id: Gate authorization ID (required for staged_chunk after chunk 0).
            verify_checksum: Whether to verify SHA-256 before streaming.

        Yields:
            Parsed JSON object per line.

        Raises:
            Error: On checksum mismatch, missing file, or invalid JSON line.
        """
        local_path = self.resolve_chunk_path(chunk, gate_decision_id)
        if not local_path.is_file():
            raise Error(f"Resolved chunk file does not exist: {local_path=}")
        if verify_checksum:
            actual = compute_sha256(local_path)
            if not actual.startswith(chunk.sha256):
                raise Error(
                    f"Checksum mismatch for {chunk.chunk_id=}: expected prefix {chunk.sha256!r}, got {actual!r}"
                )

        with local_path.open("r", encoding="utf-8") as handle:
            for line_num, line in enumerate(handle):
                stripped = line.strip()
                if not stripped:
                    continue
                if line_num < self._sample_offset:
                    continue
                record = json.loads(stripped)
                if not isinstance(record, dict):
                    raise Error(f"JSONL line {line_num} in {local_path} is not a JSON object.")
                self._sample_offset = line_num + 1
                yield record

    def advance_chunk(self, decision_id: str) -> None:
        """Mark the current chunk passed and advance cursor to the next chunk."""
        if self._chunk_index >= len(self._chunks):
            raise Error("No remaining chunks to advance.")
        completed = self._chunks[self._chunk_index]
        self.on_chunk_gate_passed(completed, decision_id)
        self._chunk_index += 1
        self._sample_offset = 0

    def state_dict(self) -> dict[str, int]:
        """Serialize deterministic data cursor state for checkpointing."""
        return {
            "chunk_index": self._chunk_index,
            "sample_offset": self._sample_offset,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore data cursor state from a checkpoint."""
        chunk_index = int(state["chunk_index"])
        sample_offset = int(state["sample_offset"])
        if chunk_index < 0 or chunk_index > len(self._chunks):
            raise ValueError(f"Invalid chunk_index in state: {chunk_index=}")
        if sample_offset < 0:
            raise ValueError(f"Invalid sample_offset in state: {sample_offset=}")
        self._chunk_index = chunk_index
        self._sample_offset = sample_offset


class SharedNasChunkSource(ChunkSource):
    """Reads immutable chunks directly from a shared read-only NAS mount (no copy/GC)."""

    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        del gate_decision_id
        return pathlib.Path(chunk.uri)

    def on_chunk_gate_passed(self, chunk: ChunkSpec, decision_id: str) -> None:
        # Shared NAS files are read-only; never delete them from the worker.
        del chunk, decision_id


class LocalFullChunkSource(ChunkSource):
    """Reads full local datasets for standalone worker operation."""

    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        del gate_decision_id
        return pathlib.Path(chunk.uri)

    def on_chunk_gate_passed(self, chunk: ChunkSpec, decision_id: str) -> None:
        del chunk, decision_id


class StagedChunkSource(ChunkSource):
    """Stages one authorized chunk into bounded local disk and GCs it after gate PASS."""

    def __init__(self, chunks: list[ChunkSpec], staging_dir: pathlib.Path) -> None:
        super().__init__(chunks)
        self._staging_dir = staging_dir
        self._staging_dir.mkdir(parents=True, exist_ok=True)
        self._staged_paths: dict[str, pathlib.Path] = {}

    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        # Never prefetch or stage chunks beyond index 0 without an explicit gate decision.
        if self._chunk_index > 0 and not gate_decision_id:
            raise Error(
                f"Gate decision ID required before staging chunk {chunk.chunk_id!r} (index={self._chunk_index})."
            )
        source_path = pathlib.Path(chunk.uri)
        if not source_path.is_file():
            raise Error(f"Upstream chunk source not found: {source_path=}")
        dest_path = self._staging_dir / f"{chunk.chunk_id}.jsonl"
        if not dest_path.is_file():
            tmp_path = self._staging_dir / f".{chunk.chunk_id}.tmp"
            shutil.copy2(source_path, tmp_path)
            tmp_path.replace(dest_path)
        self._staged_paths[chunk.chunk_id] = dest_path
        return dest_path

    def on_chunk_gate_passed(self, chunk: ChunkSpec, decision_id: str) -> None:
        if not decision_id:
            raise Error("Cannot GC staged chunk without a valid gate decision_id.")
        staged = self._staged_paths.pop(chunk.chunk_id, self._staging_dir / f"{chunk.chunk_id}.jsonl")
        if staged.is_file():
            staged.unlink()


def create_chunk_source(
    dataset_source: str,
    chunks: list[ChunkSpec],
    staging_dir: pathlib.Path | None = None,
) -> ChunkSource:
    """Instantiate the appropriate ChunkSource adapter for dataset_source."""
    if dataset_source == "shared_nas":
        return SharedNasChunkSource(chunks)
    if dataset_source == "local_full":
        return LocalFullChunkSource(chunks)
    if dataset_source == "staged_chunk":
        if staging_dir is None:
            raise ValueError("staging_dir is required when dataset_source='staged_chunk'.")
        return StagedChunkSource(chunks, staging_dir)
    raise ValueError(f"Unsupported dataset_source: {dataset_source!r}")
