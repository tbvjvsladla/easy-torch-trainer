#!/usr/bin/env python3
"""Layer-0 training hardware telemetry watchdog (coexists with node-blackbox without sudo).

Samples GPU temperature, power draw/limit, thermal throttling, VRAM, host RAM, and disk free space
into a JSONL stream (output/<run_id>/hw_telemetry.jsonl) during training runs.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime
import json
import logging
import math
import pathlib
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)

MIN_INTERVAL_SEC = 1.0


def _float_or_default(value: Any, default: float) -> float:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


@dataclasses.dataclass(frozen=True)
class Thresholds:
    """Warning and critical hardware thresholds for long-running training."""

    enabled: bool = True
    temp_warn_c: float = 88.0
    temp_crit_c: float = 92.0
    disk_warn_gib: float = 100.0
    disk_crit_gib: float = 30.0
    host_ram_warn_mib: float = 4096.0
    host_ram_crit_mib: float = 1024.0
    interval_sec: float = 30.0

    @classmethod
    def from_manifest(cls, manifest: Mapping[str, Any] | None) -> Thresholds:
        """Build thresholds from manifest.host_safety.training_hw_monitor if present."""
        safety = (manifest or {}).get("host_safety")
        if not isinstance(safety, Mapping):
            return cls()
        cfg = safety.get("training_hw_monitor")
        if not isinstance(cfg, Mapping):
            return cls()
        raw_enabled = cfg.get("enabled", cls.enabled)
        enabled = raw_enabled if isinstance(raw_enabled, bool) else cls.enabled
        interval = max(MIN_INTERVAL_SEC, _float_or_default(cfg.get("interval_sec"), cls.interval_sec))
        return cls(
            enabled=enabled,
            temp_warn_c=_float_or_default(cfg.get("temp_warn_c"), cls.temp_warn_c),
            temp_crit_c=_float_or_default(cfg.get("temp_crit_c"), cls.temp_crit_c),
            disk_warn_gib=_float_or_default(cfg.get("disk_warn_gib"), cls.disk_warn_gib),
            disk_crit_gib=_float_or_default(cfg.get("disk_crit_gib"), cls.disk_crit_gib),
            host_ram_warn_mib=_float_or_default(cfg.get("host_ram_warn_mib"), cls.host_ram_warn_mib),
            host_ram_crit_mib=_float_or_default(cfg.get("host_ram_crit_mib"), cls.host_ram_crit_mib),
            interval_sec=interval,
        )


def _float_or_none(raw: str) -> float | None:
    text = raw.strip()
    if not text or text in ("[N/A]", "N/A", "[Not Supported]"):
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def sample_gpus() -> list[dict[str, Any]]:
    """Query local GPUs via nvidia-smi without requiring root privileges."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,clocks_event_reasons.hw_thermal_slowdown",
        "--format=csv,noheader,nounits",
    ]
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("hw_watchdog nvidia-smi probe unavailable: %s", exc)
        return []
    if completed.returncode != 0 or not completed.stdout.strip():
        logger.debug("hw_watchdog nvidia-smi returned code=%s", completed.returncode)
        return []

    gpus: list[dict[str, Any]] = []
    for line in completed.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        thermal_flag = parts[7].lower() if len(parts) > 7 else ""
        gpus.append(
            {
                "index": int(parts[0]) if parts[0].isdigit() else 0,
                "util_pct": _float_or_none(parts[1]),
                "vram_used_mib": _float_or_none(parts[2]),
                "vram_total_mib": _float_or_none(parts[3]),
                "temp_c": _float_or_none(parts[4]),
                "power_w": _float_or_none(parts[5]),
                "power_limit_w": _float_or_none(parts[6]),
                "hw_thermal_slowdown": thermal_flag == "active",
            }
        )
    return gpus


def sample_host_mem_available_mib(meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo")) -> int | None:
    """Return MemAvailable in MiB from /proc/meminfo."""
    if not meminfo_path.is_file():
        return None
    try:
        lines = meminfo_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        logger.debug("hw_watchdog failed to read %s: %s", meminfo_path, exc)
        return None
    for line in lines:
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) // 1024
    return None


def _existing_ancestor(path: pathlib.Path) -> pathlib.Path:
    """Return the nearest existing directory ancestor for disk_usage queries."""
    candidate = path
    while not candidate.exists() and candidate.parent != candidate:
        candidate = candidate.parent
    return candidate


def evaluate_sample(sample: Mapping[str, Any], thresholds: Thresholds) -> tuple[str, list[str]]:
    """Classify a hardware sample as ok | warn | crit with concise alert reasons."""
    alerts: list[str] = []
    severity = "ok"

    def escalate(level: str, message: str) -> None:
        nonlocal severity
        alerts.append(message)
        if level == "crit" or severity == "ok":
            severity = level

    for gpu in sample.get("gpus") or []:
        idx = gpu.get("index", 0)
        temp = gpu.get("temp_c")
        if temp is not None:
            if temp >= thresholds.temp_crit_c:
                escalate("crit", f"gpu{idx}_temp={temp:.1f}C>={thresholds.temp_crit_c:.0f}C")
            elif temp >= thresholds.temp_warn_c:
                escalate("warn", f"gpu{idx}_temp={temp:.1f}C>={thresholds.temp_warn_c:.0f}C")
        if gpu.get("hw_thermal_slowdown"):
            escalate("crit", f"gpu{idx}_hw_thermal_slowdown=active")

    disk_free = sample.get("disk_free_gib")
    if disk_free is not None:
        if disk_free <= thresholds.disk_crit_gib:
            escalate("crit", f"disk_free={disk_free:.1f}GiB<={thresholds.disk_crit_gib:.0f}GiB")
        elif disk_free <= thresholds.disk_warn_gib:
            escalate("warn", f"disk_free={disk_free:.1f}GiB<={thresholds.disk_warn_gib:.0f}GiB")

    host_ram = sample.get("host_ram_avail_mib")
    if host_ram is not None:
        if host_ram <= thresholds.host_ram_crit_mib:
            escalate("crit", f"host_ram_avail={host_ram}MiB<={thresholds.host_ram_crit_mib:.0f}MiB")
        elif host_ram <= thresholds.host_ram_warn_mib:
            escalate("warn", f"host_ram_avail={host_ram}MiB<={thresholds.host_ram_warn_mib:.0f}MiB")

    return severity, alerts


def collect_sample(disk_path: pathlib.Path, thresholds: Thresholds) -> dict[str, Any]:
    """Collect one timestamped GPU + host RAM + disk telemetry snapshot."""
    now = datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat(timespec="seconds")
    disk_target = _existing_ancestor(disk_path)
    try:
        disk_free_gib: float | None = round(shutil.disk_usage(disk_target).free / (1024**3), 1)
    except OSError as exc:
        logger.warning("hw_watchdog disk_usage failed for %s: %s", disk_target, exc)
        disk_free_gib = None
    sample: dict[str, Any] = {
        "ts": now,
        "gpus": sample_gpus(),
        "host_ram_avail_mib": sample_host_mem_available_mib(),
        "disk_free_gib": disk_free_gib,
    }
    status, alerts = evaluate_sample(sample, thresholds)
    sample["status"] = status
    sample["alerts"] = alerts
    return sample


@contextlib.contextmanager
def run_in_background(
    output_jsonl: pathlib.Path,
    disk_path: pathlib.Path,
    thresholds: Thresholds | None = None,
) -> Iterator[None]:
    """Sample hardware telemetry in a daemon thread for the duration of a training step."""
    cfg = thresholds or Thresholds()
    if not cfg.enabled:
        yield
        return
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    write_failed = False

    def loop() -> None:
        nonlocal write_failed
        while not stop.is_set():
            try:
                sample = collect_sample(disk_path, cfg)
                with output_jsonl.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
                write_failed = False
            except OSError as exc:
                if not write_failed:
                    logger.warning("hw_watchdog failed to append %s: %s", output_jsonl, exc)
                    write_failed = True
            stop.wait(cfg.interval_sec)

    thread = threading.Thread(target=loop, name="hw-watchdog", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.0)


def main(argv: Sequence[str] | None = None) -> int:
    """Print one hardware telemetry sample as JSON (and optionally append to a JSONL file)."""
    parser = argparse.ArgumentParser(prog="python3 -m scripts.hw_watchdog")
    parser.add_argument("--disk-path", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--append", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)
    sample = collect_sample(args.disk_path, Thresholds())
    line = json.dumps(sample, ensure_ascii=False)
    if args.append is not None:
        args.append.parent.mkdir(parents=True, exist_ok=True)
        with args.append.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
