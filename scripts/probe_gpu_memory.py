"""Bounded, read-only NVIDIA whole-device memory observations (not process attribution)."""

import argparse
import csv
import io
import json
import math
import subprocess
import time
from datetime import datetime, timezone

COMMAND = (
    "nvidia-smi",
    "--query-gpu=uuid,name,memory.total,memory.used,memory.free",
    "--format=csv,noheader,nounits",
)
MISSING = {"N/A", "[N/A]", "[Not Supported]", "Not Supported"}
MEMORY_FIELDS = ("total_mib", "used_mib", "free_mib")


def parse_devices(output):
    """Keep driver values independent: total need not equal used plus free."""
    devices = []
    seen = set()
    for row in csv.reader(io.StringIO(output), strict=True, skipinitialspace=True):
        if not row or not any(value.strip() for value in row):
            continue
        if len(row) != 5:
            raise ValueError("expected five NVIDIA query columns")
        uuid, name = (value.strip() for value in row[:2])
        if not uuid.startswith("GPU-") or not name or uuid in seen:
            raise ValueError("invalid or duplicate GPU identity")
        seen.add(uuid)
        device = {"uuid": uuid, "name": name}
        for key, raw in zip(MEMORY_FIELDS, row[2:]):
            value = None if raw.strip() in MISSING else float(raw.strip())
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError("invalid GPU memory reading")
            device[key] = value
        devices.append(device)
    if not devices:
        raise ValueError("NVIDIA query returned no devices")
    return devices


def probe(samples=10, interval=1.0):
    """Retain partial evidence on failure; command execution always has a timeout."""
    report = {
        "status": "failed",
        "scope": "whole_gpu_all_applications_not_dsnnml_attributed",
        "identity": "GPU UUID; CUDA ordinal mapping is not inferred",
        "peak_semantics": "maximum observed used MiB; short peaks may be missed",
        "requested_samples": samples,
        "interval_seconds": interval,
        "observations": [],
        "devices": [],
    }
    started = time.monotonic()
    aggregates = {}
    try:
        if type(samples) is not int or not 1 <= samples <= 600:
            raise ValueError("samples must be an integer in [1, 600]")
        if (isinstance(interval, bool) or not isinstance(interval, (int, float))
                or not math.isfinite(interval) or not 0.1 <= interval <= 60):
            raise ValueError("interval must be finite and in [0.1, 60] seconds")
        for index in range(samples):
            if index:
                time.sleep(interval)
            timestamp = datetime.now(timezone.utc).isoformat()
            query_started = time.monotonic()
            result = subprocess.run(
                COMMAND, capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=5, check=True,
            )
            devices = parse_devices(result.stdout)
            report["observations"].append({
                "query_started_at_utc": timestamp,
                "elapsed_seconds": query_started - started,
                "query_duration_seconds": time.monotonic() - query_started,
                "devices": devices,
            })
            identities = {device["uuid"] for device in devices}
            if index and identities != set(aggregates):
                raise ValueError("GPU device set changed during sampling")
            for device in devices:
                entry = aggregates.setdefault(device["uuid"], {
                    "uuid": device["uuid"], "name": device["name"],
                    "observed_samples": 0, "missing_memory_samples": 0,
                    "max_observed_used_mib": None,
                })
                entry["observed_samples"] += 1
                if any(device[key] is None for key in MEMORY_FIELDS):
                    entry["missing_memory_samples"] += 1
                used = device["used_mib"]
                previous = entry["max_observed_used_mib"]
                if used is not None:
                    entry["max_observed_used_mib"] = used if previous is None else max(previous, used)
        report["status"] = (
            "partial" if any(entry["missing_memory_samples"] for entry in aggregates.values())
            else "complete"
        )
    except (OSError, subprocess.SubprocessError, ValueError, csv.Error) as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    report["devices"] = list(aggregates.values())
    report["elapsed_seconds"] = time.monotonic() - started
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--interval", type=float, default=1.0)
    args = parser.parse_args(argv)
    report = probe(args.samples, args.interval)
    # Invalid non-finite CLI input must not produce non-standard JSON NaN/Infinity.
    if not math.isfinite(args.interval):
        report["interval_seconds"] = None
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
