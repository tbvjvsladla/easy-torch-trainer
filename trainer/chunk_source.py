"""ChunkSource abstraction supporting NAS and custom paths with automatic Full/Chunk handling."""

from __future__ import annotations

import abc
import dataclasses
import hashlib
import json
import pathlib
from collections.abc import Iterator, Mapping
from typing import Any

VALID_DATASET_SOURCES = ("nas", "custom")
VALID_DATASET_LAYOUTS = ("full", "chunk")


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


def detect_dataset_layout(dataset_path: pathlib.Path) -> str:
    """Detect whether a dataset path represents a full dataset or a chunked dataset.

    Args:
        dataset_path: Path to a JSONL dataset file, directory, or chunk manifest JSON.

    Returns:
        "chunk" if the path is a chunk manifest (or declares dataset_layout="chunk"),
        otherwise "full".

    Raises:
        Error: If dataset_path does not exist.
    """
    if not dataset_path.exists():
        raise Error(f"Dataset path not found: {dataset_path=}")
    if dataset_path.is_file() and dataset_path.suffix.lower() == ".json":
        with dataset_path.open("r", encoding="utf-8") as handle:
            raw = json.load(handle)
        if isinstance(raw, dict):
            declared = raw.get("dataset_layout")
            if declared in VALID_DATASET_LAYOUTS:
                return str(declared)
            if isinstance(raw.get("chunks"), list) and raw["chunks"]:
                return "chunk"
    return "full"


def load_chunk_manifest(manifest_path: pathlib.Path) -> tuple[str, str, list[ChunkSpec]]:
    """Load and validate a chunk manifest JSON file.

    Args:
        manifest_path: Path to chunk_manifest.json.

    Returns:
        Tuple of (dataset_source, dataset_layout, ordered list of ChunkSpec).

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
    dataset_layout = str(raw.get("dataset_layout", "chunk"))
    raw_chunks = raw.get("chunks")
    if dataset_source not in VALID_DATASET_SOURCES:
        raise Error(f"Invalid dataset_source in manifest: {dataset_source=}")
    if dataset_layout not in VALID_DATASET_LAYOUTS:
        raise Error(f"Invalid dataset_layout in manifest: {dataset_layout=}")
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
    return str(dataset_source), dataset_layout, specs


class ChunkSource(abc.ABC):
    """Abstract dataset provider supporting NAS and custom paths in Full or Chunk layout."""

    def __init__(self, chunks: list[ChunkSpec], dataset_layout: str = "chunk") -> None:
        if not chunks:
            raise ValueError("ChunkSource requires at least one ChunkSpec.")
        if dataset_layout not in VALID_DATASET_LAYOUTS:
            raise ValueError(f"Unsupported dataset_layout: {dataset_layout!r}")
        self._chunks = list(chunks)
        self._dataset_layout = dataset_layout
        self._chunk_index = 0
        self._sample_offset = 0
        self._previous_chunk_path: pathlib.Path | None = None

    @property
    def chunks(self) -> tuple[ChunkSpec, ...]:
        """Return immutable tuple of configured chunks."""
        return tuple(self._chunks)

    @property
    def dataset_layout(self) -> str:
        """Return 'full' or 'chunk'."""
        return self._dataset_layout

    @property
    def requires_next_chunk_request(self) -> bool:
        """Return True when the dataset is chunked and further chunks should be requested."""
        return self._dataset_layout == "chunk"

    @abc.abstractmethod
    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        """Resolve a readable local path for the authorized chunk."""

    @abc.abstractmethod
    def on_next_chunk_received(self, previous_path: pathlib.Path, next_path: pathlib.Path) -> None:
        """Handle cleanup policy when the next chunk has been received."""

    def iter_chunk_records(
        self,
        chunk: ChunkSpec,
        gate_decision_id: str | None = None,
        verify_checksum: bool = True,
    ) -> Iterator[dict[str, Any]]:
        """Yield JSONL records from a single authorized chunk starting at sample_offset.

        Args:
            chunk: Target ChunkSpec to stream.
            gate_decision_id: Gate authorization ID (required after chunk 0 in chunk layout).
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

        if self._previous_chunk_path is not None and self._previous_chunk_path != local_path:
            self.on_next_chunk_received(self._previous_chunk_path, local_path)
        self._previous_chunk_path = local_path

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
        if not decision_id:
            raise Error("A non-empty gate decision_id is required to advance chunk.")
        if self._chunk_index >= len(self._chunks):
            raise Error("No remaining chunks to advance.")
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


class NasChunkSource(ChunkSource):
    """Reads Full or Chunk datasets directly from NAS; never deletes previous data."""

    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        if self._dataset_layout == "chunk" and self._chunk_index > 0 and not gate_decision_id:
            raise Error(
                f"Gate decision ID required before reading next NAS chunk {chunk.chunk_id!r} "
                f"(index={self._chunk_index})."
            )
        return pathlib.Path(chunk.uri)

    def on_next_chunk_received(self, previous_path: pathlib.Path, next_path: pathlib.Path) -> None:
        # NAS data is shared/read-only; previous chunks are never deleted.
        del previous_path, next_path


class CustomChunkSource(ChunkSource):
    """Reads Full or Chunk datasets from a custom local path; deletes previous chunk after next arrives."""

    def resolve_chunk_path(self, chunk: ChunkSpec, gate_decision_id: str | None) -> pathlib.Path:
        if self._dataset_layout == "chunk" and self._chunk_index > 0 and not gate_decision_id:
            raise Error(
                f"Gate decision ID required before reading next custom chunk {chunk.chunk_id!r} "
                f"(index={self._chunk_index})."
            )
        return pathlib.Path(chunk.uri)

    def on_next_chunk_received(self, previous_path: pathlib.Path, next_path: pathlib.Path) -> None:
        if self._dataset_layout != "chunk":
            return
        if next_path.is_file() and previous_path.is_file() and previous_path != next_path:
            previous_path.unlink()


def create_chunk_source(
    dataset_source: str,
    chunks: list[ChunkSpec],
    dataset_layout: str = "chunk",
) -> ChunkSource:
    """Instantiate the appropriate ChunkSource adapter for dataset_source ('nas' | 'custom')."""
    if dataset_source == "nas":
        return NasChunkSource(chunks, dataset_layout=dataset_layout)
    if dataset_source == "custom":
        return CustomChunkSource(chunks, dataset_layout=dataset_layout)
    raise ValueError(f"Unsupported dataset_source: {dataset_source!r} (expected 'nas' or 'custom').")
