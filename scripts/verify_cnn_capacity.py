"""Retain a bounded real-HTTP CNN capacity matrix, with optional explicit limits.

This is a local evidence tool, not production admission or engineering acceptance.
Only new output directories are accepted. No remote services or quotas are changed.
"""

import argparse
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._gpu_memory_session import GPUMemorySession  # noqa: E402
from scripts.generate_minimal_cnn_dataset import generate  # noqa: E402
from scripts.verify_cnn_api_scheduling import verify  # noqa: E402

LIMITS = {
    "max_case_seconds", "max_windows_job_commit_bytes", "max_linux_observed_rss_bytes",
    "max_gpu_used_mib_by_uuid", "require_run_overlap",
}


def _positive(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def validate_limits(limits, gpu_memory):
    if not isinstance(limits, dict) or set(limits) - LIMITS:
        raise ValueError("limits must be an object containing only documented fields")
    for name, value in limits.items():
        if name == "require_run_overlap":
            if type(value) is not bool:
                raise ValueError("require_run_overlap must be boolean")
        elif name == "max_gpu_used_mib_by_uuid":
            if (not gpu_memory or not isinstance(value, dict) or not value or any(
                not isinstance(key, str) or not key.startswith("GPU-") or not _positive(limit)
                for key, limit in value.items()
            )):
                raise ValueError("GPU limits require GPU sampling and positive limits keyed by GPU UUID")
        elif not _positive(value):
            raise ValueError(name + " must be finite and positive")


def evaluate_case(case, limits):
    """No guessed thresholds: compare available evidence, fail on absent values."""
    violations = []
    if "error" in case:
        violations.append("case_execution_error")
    api = case.get("api", {})
    resources = case.get("resources", {})
    final = resources.get("final") or {}
    if api.get("status") != "succeeded":
        violations.append("training_or_delivery_failed")
    if resources.get("status") != "complete":
        violations.append("resource_sampling_incomplete")
    resource_platform = case.get("resource_platform")
    if resource_platform not in {"windows", "linux"}:
        violations.append("unsupported_resource_platform")
    field = "active_processes" if resource_platform == "windows" else "observed_live_processes"
    active = final.get(field)
    if type(active) is not int or active != 0:
        violations.append("final_observed_processes_not_zero_or_missing")
    gpu = case.get("gpu_memory")
    if gpu is not None and gpu.get("status") != "complete":
        violations.append("gpu_sampling_incomplete")
    readings = {
        "max_case_seconds": case.get("wall_seconds"),
        "max_windows_job_commit_bytes": (
            final.get("job_peak_commit_bytes") if resource_platform == "windows" else None
        ),
        "max_linux_observed_rss_bytes": (
            resources.get("max_sampled_rss_sum_bytes") if resource_platform == "linux" else None
        ),
    }
    checks = []
    for name, limit in limits.items():
        if name == "require_run_overlap":
            if limit and case["slots"] == 2:
                observed = api.get("confirmed_run_overlap_seconds")
                passed = _positive(observed)
            else:
                continue
        elif name == "max_gpu_used_mib_by_uuid":
            for uuid, maximum in limit.items():
                observed = (gpu or {}).get("max_observed_used_mib_by_uuid", {}).get(uuid)
                passed = (_positive(observed) or type(observed) in (int, float) and observed == 0)
                passed = bool(passed and observed <= maximum)
                checks.append({"name": name, "uuid": uuid, "limit": maximum,
                               "observed": observed, "passed": passed})
                if not passed:
                    violations.append(name + ":" + uuid)
            continue
        else:
            observed = readings[name]
            passed = (_positive(observed) or type(observed) in (int, float) and observed == 0)
            passed = bool(passed and observed <= limit)
        checks.append({"name": name, "limit": limit, "observed": observed, "passed": passed})
        if not passed:
            violations.append(name)
    return {"status": "failed" if violations else "passed", "violations": violations,
            "checks": checks, "limits_requested": bool(limits), "production_approved": False}


def _resources():
    if os.name == "nt":
        from scripts._windows_job_resources import OwnedJobResources
        return "windows", OwnedJobResources()
    if sys.platform.startswith("linux"):
        from scripts._linux_process_resources import OwnedLinuxResources
        return "linux", OwnedLinuxResources()
    raise ValueError("capacity observations support only Windows or Linux")


def _write(path, report):
    # Caller owns a newly created evidence directory. Exclusive creation prevents overwrite.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def run_matrix(output_dir, *, device="cpu", grid_sizes=(8,), batch_sizes=(8,), slots=(1, 2),
               repeats=1, epochs=4, timeout=120.0, gpu_memory=False, limits=None):
    limits = {} if limits is None else limits
    validate_limits(limits, gpu_memory)
    for name, values, lower, upper in (
        ("grid_sizes", grid_sizes, 2, 256), ("batch_sizes", batch_sizes, 1, 24), ("slots", slots, 1, 2),
    ):
        if (not isinstance(values, (list, tuple)) or not values or any(
            type(value) is not int or not lower <= value <= upper for value in values
        ) or len(values) != len(set(values))):
            raise ValueError(f"{name} must contain distinct integers in [{lower}, {upper}]")
    if type(repeats) is not int or not 1 <= repeats <= 5:
        raise ValueError("repeats must be an integer in [1, 5]")
    planned = len(grid_sizes) * len(batch_sizes) * len(slots) * repeats
    if planned > 24:
        raise ValueError("matrix is limited to 24 total cases including repeats")
    if type(epochs) is not int or not 2 <= epochs <= 100 or not _positive(timeout) or timeout > 1800:
        raise ValueError("epochs must be in [2, 100]; timeout must be finite in (0, 1800]")
    if not isinstance(device, str) or not (device in {"cpu", "cuda"} or (
        device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit()
    )):
        raise ValueError("device must be cpu, cuda or cuda:N")
    if type(gpu_memory) is not bool:
        raise ValueError("gpu_memory must be boolean")
    resource_platform, _ = _resources()
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    from dsnnml import __version__
    report = {
        "schema_version": "1.0", "version": __version__, "python": platform.python_version(),
        "platform": platform.platform(), "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "failed", "planned_cases": planned, "completed_cases": 0, "cases": [],
        "config": {"device": device, "grid_sizes": list(grid_sizes), "batch_sizes": list(batch_sizes),
                   "slots": list(slots), "repeats": repeats, "epochs": epochs, "timeout": timeout,
                   "gpu_memory": gpu_memory, "limits": limits},
        "diagnostic_dir": str(directory), "diagnostic_report_saved": False,
        "production_approved": False,
        "scope": "Synthetic 24/8/8 samples and fixed channels [4,8], two HTTP orders per case. "
                 "Per-case limits are offline observations, not admission or engineering acceptance. "
                 "Linux observed RSS and Windows commit are different measures. GPU memory includes "
                 "all applications; final zero observed processes does not prove full resource release. "
                 "API timeout excludes preparation and cleanup. Failures stop subsequent cases.",
    }
    try:
        _write(directory / "config.json", report["config"])
        for index, (size, batch, workers, repeat) in enumerate(itertools.product(
            grid_sizes, batch_sizes, slots, range(repeats)
        )):
            case_dir = directory / f"case-{index:03d}"
            case_dir.mkdir()
            _, resources = _resources()
            gpu = GPUMemorySession() if gpu_memory else None
            case = {"index": index, "grid_size": size, "batch_size": batch, "slots": workers,
                    "repeat": repeat, "resource_platform": resource_platform, "status": "failed"}
            started = time.monotonic()
            try:
                generated = generate(case_dir / "data", grid_size=size, batch_size=batch)
                case["request_sha256"] = hashlib.sha256(generated["request"].read_bytes()).hexdigest()
                with gpu if gpu is not None else nullcontext():
                    case["api"] = verify(generated["request"], case_dir / "jobs", max_workers=workers,
                                         device=device, epochs=epochs, timeout=timeout, resources=resources)
            except Exception as exc:
                case["error"] = {"type": type(exc).__name__, "message": str(exc)}
            case["wall_seconds"] = time.monotonic() - started
            case["resources"] = resources.report()
            if gpu is not None:
                case["gpu_memory"] = gpu.report()
            case["assessment"] = evaluate_case(case, limits)
            if "error" not in case and case["assessment"]["status"] == "passed":
                case["status"] = "succeeded"
            report["cases"].append(case)
            report["completed_cases"] = len(report["cases"])
            _write(case_dir / "report.json", case)
            if case["status"] != "succeeded":
                break
        if len(report["cases"]) == planned and all(case["status"] == "succeeded" for case in report["cases"]):
            report["status"] = "succeeded"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    try:
        report["diagnostic_report_saved"] = True
        _write(directory / "report.json", report)
    except OSError as exc:
        report["status"] = "failed"
        report["diagnostic_report_saved"] = False
        report["diagnostic_write_error"] = str(exc)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--grid-sizes", type=int, nargs="+", default=[8])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8])
    parser.add_argument("--slots", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--gpu-memory", action="store_true")
    parser.add_argument("--limits", type=Path, help="Explicit local observation thresholds as JSON; no production defaults")
    args = parser.parse_args(argv)
    try:
        limits = json.loads(args.limits.read_text(encoding="utf-8")) if args.limits else {}
        report = run_matrix(args.output_dir, device=args.device, grid_sizes=args.grid_sizes,
                            batch_sizes=args.batch_sizes, slots=args.slots, repeats=args.repeats,
                            epochs=args.epochs, timeout=args.timeout, gpu_memory=args.gpu_memory, limits=limits)
    except Exception as exc:
        report = {"status": "failed", "error": {"type": type(exc).__name__, "message": str(exc)},
                  "diagnostic_report_saved": False, "production_approved": False}
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
