"""Observe two CNN orders in an owned real HTTP service with one or two slots."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._smoke_http import smoke_client  # noqa: E402

DEFAULT_REQUEST = ROOT / "sample_data/minimal_cnn_field/production_order.local.json"
TERMINAL = {"succeeded", "failed", "canceled"}


def confirmed_overlap(windows):
    """Lower bound between first response-end and last request-start per Run.

Non-atomic polling cannot establish overlap from one cycle's statuses. Multiple
RUNNING observations bound an interval because a Run cannot re-enter RUNNING.
"""
    if len(windows) != 2 or any(len(window) < 2 for window in windows):
        return 0.0
    return max(0.0, min(window[-1][0] for window in windows) - max(window[0][1] for window in windows))


def verify(request_path, jobs_dir, *, max_workers=1, timeout=120.0, device="cpu", epochs=20, resources=None):
    if resources is not None and os.name != "nt" and not sys.platform.startswith("linux"):
        resources.bind(None)
        raise ValueError("resource sampling is supported only on Windows or Linux")
    if type(max_workers) is not int or max_workers not in (1, 2):
        raise ValueError("max_workers must be 1 or 2")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if type(epochs) is not int or not 2 <= epochs <= 100:
        raise ValueError("epochs must be between 2 and 100")
    request = json.loads(Path(request_path).read_text(encoding="utf-8"))
    nodes = request["recipe_snapshot"]["nodes"]
    if len(nodes) != 1 or nodes[0]["component"] != "CNNFieldEncoder":
        raise ValueError("scheduling probe requires a single CNN node")
    jobs, windows, finished = [], {}, {}
    with smoke_client(Path(jobs_dir), timeout, "http", max_workers=max_workers, resources=resources) as (client, metadata):
        deadline = time.monotonic() + timeout
        try:
            for index in range(2):
                order = copy.deepcopy(request)
                order["device"] = device
                order["idempotency_key"] = "cnn-scheduling-" + uuid.uuid4().hex
                parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
                parameters.update(epochs=epochs, seed=42 + index)
                response = client.post("/production-orders", json=order)
                response.raise_for_status()
                job = response.json()["job_id"]
                if job in jobs:
                    raise RuntimeError("orders unexpectedly share a Run")
                jobs.append(job)
                windows[job] = []
            while len(finished) != len(jobs):
                if resources is not None:
                    resources.sample()
                if time.monotonic() >= deadline:
                    raise TimeoutError("API scheduling probe deadline exceeded")
                for job in jobs:
                    if job in finished:
                        continue
                    started = time.monotonic()
                    response = client.get(f"/jobs/{job}")
                    ended = time.monotonic()
                    response.raise_for_status()
                    info = response.json()
                    if info["status"] == "running":
                        # Only first/last observations are needed; bounded state.
                        sample = (started, ended)
                        windows[job] = windows[job][:1] + [sample] if windows[job] else [sample]
                    if info["status"] in TERMINAL:
                        if info["status"] != "succeeded":
                            raise RuntimeError(f"CNN Run {job}: {info['status']}: {info.get('error')}")
                        finished[job] = info
                time.sleep(0.05)
            deliveries = []
            for job in jobs:
                stages = client.get(f"/jobs/{job}/stages")
                stages.raise_for_status()
                stage = stages.json()
                if len(stage) != 1 or stage[0]["execution_runtime"]["executor"] != "node_process":
                    raise RuntimeError("expected isolated node_process execution")
                model = client.get(f"/jobs/{job}/model")
                model.raise_for_status()
                import onnx
                onnx.checker.check_model(onnx.load_from_string(model.content))
                deliveries.append({"job_id": job, "onnx_bytes": len(model.content), "executor": "node_process"})
            overlap = confirmed_overlap([windows[job] for job in jobs])
            if max_workers == 1 and overlap > 0:
                raise RuntimeError("single-slot service has overlapping Run intervals")
            result = {
                **metadata, "status": "succeeded", "device": device, "max_workers": max_workers, "epochs": epochs,
                "deliveries": deliveries, "confirmed_run_overlap_seconds": overlap,
                "overlap_observed": overlap > 0,
                "scope": "Synthetic HTTP/JobManager scheduling only. Run intervals include preparation/export; "
                         "not simultaneous GPU kernels or host resource peaks. No overlap observed is inconclusive "
                         "for two slots. Production default remains one slot.",
            }
        finally:
            for job in jobs:
                if job not in finished:
                    try:
                        client.post(f"/jobs/{job}/cancel", json={"reason": "scheduling probe cleanup"})
                    except Exception:
                        pass  # Owned service lifespan/process containment is the final cleanup backstop.
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    parser.add_argument("--max-workers", type=int, choices=(1, 2), default=1)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--sample-resources", action="store_true",
                        help="Read Windows Job Object accounting or Linux observed /proc tree RSS/CPU; no GPU sampling")
    parser.add_argument("--diagnostic-dir", type=Path,
                        help="Create a NEW directory and retain synthetic Run evidence on success/failure; never reuse")
    args = parser.parse_args()
    diagnostic_dir = None
    resources = None
    if args.sample_resources:
        if sys.platform.startswith("linux"):
            from scripts._linux_process_resources import OwnedLinuxResources
            resources = OwnedLinuxResources()
        else:
            from scripts._windows_job_resources import OwnedJobResources
            resources = OwnedJobResources()
    try:
        if args.diagnostic_dir is not None:
            candidate = args.diagnostic_dir.resolve()
            candidate.mkdir(parents=True, exist_ok=False)
            diagnostic_dir = candidate
            result = verify(args.request, diagnostic_dir / "jobs", max_workers=args.max_workers,
                            timeout=args.timeout, device=args.device, epochs=args.epochs, resources=resources)
        else:
            with tempfile.TemporaryDirectory(prefix="dsnnml-cnn-api-scheduling-") as temporary:
                result = verify(args.request, temporary, max_workers=args.max_workers,
                                timeout=args.timeout, device=args.device, epochs=args.epochs, resources=resources)
    except Exception as exc:
        result = {"status": "failed", "error_type": type(exc).__name__, "error": str(exc),
                  "device": args.device, "max_workers": args.max_workers,
                  "scope": "Probe failed; no scheduling/capacity acceptance. Cleanup was attempted."}
    if resources is not None:
        result["resources"] = resources.report()
        if result["resources"]["status"] != "complete":
            result["status"] = "failed"
    if diagnostic_dir is not None:
        result["diagnostic_dir"] = str(diagnostic_dir)
        result["retained_evidence"] = True
        result["diagnostic_report_saved"] = True
        # This is an opt-in, freshly created local directory, not a production Run.
        try:
            (diagnostic_dir / "report.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
            )
        except OSError as exc:
            # Disk/permission failure must not hide the original training error.
            result["status"] = "failed"
            result["diagnostic_report_saved"] = False
            result["diagnostic_write_error"] = f"{type(exc).__name__}: {exc}"
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0 if result["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(main())
