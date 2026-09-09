"""Compare eager and mapped CNN reading/statistics in isolated CPU processes.

This is a synthetic reader probe, not a training RSS/VRAM or production SLA.
Only this invocation's temporary files are removed; no service is started.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _peak_rss_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                    "PagefileUsage", "PeakPagefileUsage",
                )
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        info = Counters()
        info.cb = ctypes.sizeof(info)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(info), info.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(info.PeakWorkingSetSize)
    import resource

    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if sys.platform == "darwin" else value * 1024)


def _measure(mode, path, scratch):
    from dsnnml.training.cnn_data import load_cnn_dataset, open_cnn_dataset

    def eager_statistics(data):
        result = []
        for values, axes in ((data.train_grids, (0, 2, 3)), (data.train_targets, 0)):
            mean = values.mean(axis=axes, dtype=np.float64).astype(np.float32)
            std = values.std(axis=axes, dtype=np.float64)
            result.extend([mean, np.where(std < 1e-6, 1, std).astype(np.float32)])
        return result

    baseline = _peak_rss_bytes()
    started = time.monotonic()
    tracemalloc.start()
    scratch_bytes = 0
    if mode == "eager":
        data = load_cnn_dataset(path)
        statistics = eager_statistics(data)
    else:
        with open_cnn_dataset(path, workspace=scratch) as data:
            statistics = data.training_statistics()
            scratch_bytes = sum(item.stat().st_size for item in scratch.rglob("*") if item.is_file())
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "mode": mode, "elapsed_seconds": time.monotonic() - started,
        "traced_allocation_peak_bytes": peak,
        "process_peak_rss_bytes": _peak_rss_bytes(), "baseline_peak_rss_bytes": baseline,
        "scratch_bytes_while_open": scratch_bytes,
        "scratch_cleaned": not scratch.exists() or not any(scratch.iterdir()),
        "statistics": [values.tolist() for values in statistics],
    }


def probe(grid_size=256):
    from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES

    if type(grid_size) is not int or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    raw_bytes = 72 * (2 * grid_size**2 + 2) * 8
    if raw_bytes + 6 * 4096 > MAX_UNCOMPRESSED_BYTES:
        raise ValueError("probe exceeds current CNN archive budget")
    with tempfile.TemporaryDirectory(prefix="dsnnml-cnn-capacity-") as temporary:
        directory = Path(temporary)
        path = directory / "synthetic.npz"
        rng = np.random.default_rng(42)
        arrays = {}
        for split, count in (("train", 48), ("validation", 12), ("test", 12)):
            grids = np.asfortranarray(rng.normal(size=(count, 2, grid_size, grid_size)))
            arrays[split + "_grids"] = grids
            arrays[split + "_targets"] = grids.mean(axis=(2, 3))
        np.savez_compressed(path, **arrays)
        del arrays, grids
        measurements = []
        for mode in ("eager", "mapped"):
            completed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "--worker", mode,
                 "--dataset", str(path), "--scratch", str(directory / mode)],
                check=True, capture_output=True, text=True, timeout=180,
            )
            measurements.append(json.loads(completed.stdout))
        for eager, mapped in zip(measurements[0]["statistics"], measurements[1]["statistics"]):
            np.testing.assert_allclose(eager, mapped, rtol=1e-6, atol=1e-8)
        assert all(item["scratch_cleaned"] for item in measurements)
        return {
            "scope": "synthetic CPU reader + normalization only; no training or CUDA capacity claim",
            "python": sys.version.split()[0], "platform": sys.platform,
            "grid_size": grid_size, "dtype": "float64", "storage_order": "Fortran",
            "uncompressed_array_bytes": raw_bytes, "npz_bytes": path.stat().st_size,
            "statistics_match": True, "measurements": measurements,
            "limitations": "tracemalloc excludes mmap pages; RSS includes mappings/imports/page cache; "
                           "scratch excludes concurrent jobs; timings are local observations",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid-size", type=int, default=256)
    parser.add_argument("--worker", choices=("eager", "mapped"), help=argparse.SUPPRESS)
    parser.add_argument("--dataset", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker and (args.dataset is None or args.scratch is None):
        parser.error("worker requires dataset and scratch")
    result = _measure(args.worker, args.dataset, args.scratch) if args.worker else probe(args.grid_size)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
