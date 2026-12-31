#!/usr/bin/env python3
"""Hardware, Docker/venv build_method, and idempotent host-safety scanner for terraforming_node."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any


def _run_probe(cmd: Sequence[str], timeout_sec: int = 10) -> tuple[int, str]:
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        return completed.returncode, completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 127, ""


def probe_gpu() -> dict[str, Any]:
    """Query local GPU model, VRAM, memory model, and compute capability via nvidia-smi."""
    rc, out = _run_probe(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0 or not out:
        return {
            "gpus_per_node": 0,
            "gpu_model": "",
            "gpu_memory_model": "unknown",
            "gpu_vram_mib": None,
            "compute_capability": "",
        }
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    first = [part.strip() for part in lines[0].split(",")]
    gpu_model = first[0] if len(first) > 0 else ""
    mem_raw = first[1] if len(first) > 1 else ""
    cc = first[2] if len(first) > 2 else ""

    if mem_raw.isdigit():
        gpu_memory_model = "discrete"
        gpu_vram_mib: int | None = int(mem_raw)
    else:
        gpu_memory_model = "unified"
        gpu_vram_mib = None

    return {
        "gpus_per_node": len(lines),
        "gpu_model": gpu_model,
        "gpu_memory_model": gpu_memory_model,
        "gpu_vram_mib": gpu_vram_mib,
        "compute_capability": cc,
    }


def probe_build_method() -> dict[str, Any]:
    """Determine build_method: docker first if docker info succeeds, else native (locks out docker)."""
    if shutil.which("docker"):
        rc, _ = _run_probe(["docker", "info"])
        if rc == 0:
            return {
                "build_method": "docker",
                "docker_capable": True,
                "docker_capable_source": "probe:docker-info",
            }
    return {
        "build_method": "native",
        "docker_capable": False,
        "docker_capable_source": "probe:docker-info",
    }


def probe_existing_host_safety(root: pathlib.Path = pathlib.Path("/")) -> dict[str, Any]:
    """Detect existing node-blackbox / host-safety installations for idempotent skip.

    Args:
        root: Filesystem root to inspect; tests point this at a temporary tree.

    Returns:
        The host_safety section of the node manifest.
    """
    detected_providers: list[str] = []

    for unit in ("systemd-oomd", "earlyoom", "dcgm-exporter"):
        rc, out = _run_probe(["systemctl", "is-active", unit])
        if rc == 0 and out == "active":
            detected_providers.append(unit)

    # Detect existing easy-vllm-simulator host-safety artifacts if present.
    evs_marker = root / "etc/systemd/system/evs-host-watchdog.service"
    if evs_marker.exists():
        detected_providers.append("easy-vllm-simulator")

    # pstore is deliberately not a provider: it only keeps kernel crash records and
    # monitors neither OOM, heat, nor power.

    mem_total_mib: int | None = None
    meminfo = root / "proc/meminfo"
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    mem_total_mib = int(parts[1]) // 1024
                break

    existing = bool(detected_providers)
    return {
        "installed": existing,
        "detected_existing": existing,
        "detected_provider": ",".join(detected_providers),
        "idempotent_skip": existing,
        "host_ram_mib": mem_total_mib,
        "host_cpu_count": os.cpu_count(),
        "training_hw_monitor": {
            "enabled": True,
            "interval_sec": 30,
            "temp_warn_c": 88,
            "temp_crit_c": 92,
            "disk_warn_gib": 100,
            "disk_crit_gib": 30,
            "host_ram_warn_mib": 4096,
            "host_ram_crit_mib": 1024,
        },
    }


def build_scan_payload(topology: str) -> dict[str, Any]:
    """Assemble full node scan dictionary ready for manifest generation."""
    gpu_info = probe_gpu()
    build_info = probe_build_method()
    safety_info = probe_existing_host_safety()
    now_iso = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")

    return {
        "topology": topology,
        "cpu_arch": platform.machine(),
        **gpu_info,
        **build_info,
        "terraforming": {
            "complete": False,
            "scanned_at": now_iso,
        },
        "host_safety": safety_info,
    }


def write_manifest(payload: Mapping[str, Any], repo_root: pathlib.Path) -> pathlib.Path:
    """Write a scan payload to output/<topology>/manifest.yaml.

    Args:
        payload: Scan result from build_scan_payload.
        repo_root: Repository root that holds the output directory.

    Returns:
        Path of the manifest that was written.

    Raises:
        FileExistsError: If a manifest is already there; it may hold confirmed interview answers.
    """
    # Imported here so that a print-only scan still works on a host without PyYAML.
    import yaml  # type: ignore[import-untyped]

    out_path = repo_root / "output" / str(payload["topology"]) / "manifest.yaml"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8") as f:
        yaml.safe_dump(dict(payload), f, allow_unicode=True, sort_keys=False)
    return out_path


def main(argv: Sequence[str] | None = None) -> int:
    """Run hardware scan and optionally write output/<topology>/manifest.yaml."""
    parser = argparse.ArgumentParser(description="Scan GPU node for easy-torch-trainer terraforming.")
    parser.add_argument("--topology", choices=("single", "multi"), default="single")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write scan output to output/<topology>/manifest.yaml (interview fields stay pending).",
    )
    args = parser.parse_args(argv)

    payload = build_scan_payload(args.topology)
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    if args.write_manifest:
        repo_root = pathlib.Path(__file__).resolve().parent.parent
        try:
            write_manifest(payload, repo_root)
        except FileExistsError as e:
            print(f"Manifest already exists, not overwritten: {e.filename}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
