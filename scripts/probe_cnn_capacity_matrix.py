"""Run bounded synthetic CNN capacity cases; not a production admission gate.

Each case submits independent training probes concurrently. Per-worker peaks
are not simultaneous host peaks. Cases stop after the first failed group.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.probe_cnn_training_capacity import probe  # noqa: E402


def run_matrix(device="cpu", grid_sizes=(16, 32), batch_sizes=(4, 8),
               concurrency=(1, 2), timeout=180.0):
    from dsnnml import __version__
    from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES

    # Validate the entire matrix before allocating data or launching any worker.
    for name, values, minimum, maximum in (
        ("grid_sizes", grid_sizes, 2, 512),
        ("batch_sizes", batch_sizes, 1, 48),
        ("concurrency", concurrency, 1, 4),
    ):
        if not isinstance(values, (tuple, list)) or not values or any(
            type(value) is not int or not minimum <= value <= maximum for value in values
        ) or len(set(values)) != len(values):
            raise ValueError(f"{name} must contain distinct integers in [{minimum}, {maximum}]")
    if len(grid_sizes) * len(batch_sizes) * len(concurrency) > 24:
        raise ValueError("matrix is limited to 24 cases")
    if not isinstance(device, str) or not (device in {"cpu", "cuda"} or (
        device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit()
    )):
        raise ValueError("device must be cpu, cuda or cuda:N")
    if isinstance(timeout, bool) or not isinstance(timeout, (float, int)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if any(72 * (2 * size**2 + 2) * 4 + 6 * 4096 > MAX_UNCOMPRESSED_BYTES for size in grid_sizes):
        raise ValueError("matrix exceeds CNN archive budget")

    cases = []
    planned = len(grid_sizes) * len(batch_sizes) * len(concurrency)
    for size, batch, workers in itertools.product(grid_sizes, batch_sizes, concurrency):
        started = time.monotonic()
        results, errors = [], []
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(probe, device, size, batch, timeout) for _ in range(workers)]
            # Wait for all owned probes to finish/timeout and clean up before
            # ending this group. Never abandon a running subprocess on failure.
            for index, future in enumerate(futures):
                try:
                    results.append({"worker_index": index, "result": future.result()})
                except Exception as exc:
                    error = {"worker_index": index, "type": type(exc).__name__}
                    if isinstance(exc, subprocess.CalledProcessError):
                        error["returncode"] = exc.returncode
                        error["stderr_tail"] = (exc.stderr or "")[-4000:]
                    elif isinstance(exc, subprocess.TimeoutExpired):
                        error["timeout_seconds"] = exc.timeout
                    else:
                        error["message"] = str(exc)[-4000:]
                    errors.append(error)
        cases.append({
            "grid_size": size, "batch_size": batch, "requested_concurrency": workers,
            "status": "failed" if errors else "succeeded",
            "wall_seconds": time.monotonic() - started,
            "workers": results, "errors": errors,
        })
        if errors:
            break
    return {
        "version": __version__, "python": platform.python_version(), "platform": platform.platform(),
        "device": device, "planned_cases": planned, "completed_cases": len(cases),
        "status": "failed" if any(case["errors"] for case in cases) else "succeeded",
        "cases": cases,
        "limitations": "Synthetic 48/12/12 samples, fixed channels [4,8], 2 epochs; concurrent submission "
                       "does not guarantee overlapping training intervals. Per-worker RSS/CUDA/disk peaks "
                       "are not simultaneous host/GPU peaks. Includes independent data generation per probe. "
                       "No HTTP/JobManager admission, production quota or engineering accuracy acceptance.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--grid-sizes", nargs="+", type=int, default=[16, 32])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[4, 8])
    parser.add_argument("--concurrency", nargs="+", type=int, default=[1, 2])
    parser.add_argument("--timeout", type=float, default=180.0, help="Timeout per training subprocess, seconds")
    args = parser.parse_args()
    try:
        report = run_matrix(args.device, args.grid_sizes, args.batch_sizes, args.concurrency, args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
