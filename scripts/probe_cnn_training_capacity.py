"""Measure one synthetic CNN training/export/evaluation in an isolated process.

Includes per-worker process RSS high-water, selected CUDA allocator peaks and
sampled Run-directory disk usage. Not a concurrency, target-server or SLA gate.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _directory_bytes(directory):
    total = 0
    for path in directory.rglob("*"):
        try:
            if path.is_file():
                total += path.stat().st_size
        except FileNotFoundError:
            pass  # An atomic replacement/cleanup raced this observation.
    return total


def _worker(path, workspace, device, grid_size, batch_size):
    import torch

    from dsnnml import __version__
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.cnn_execution import execute_cnn_field
    from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
    from scripts.probe_cnn_data_capacity import _peak_rss_bytes

    # Keep the probe isolated and reproducible; these are not production defaults.
    torch.set_num_threads(1)
    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"}:
        raise ValueError("probe supports only cpu or cuda:N")
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; no CPU fallback")
        torch.cuda.synchronize(selected)
        torch.cuda.reset_peak_memory_stats(selected)
    workspace.mkdir(parents=True, exist_ok=True)
    context = NodeExecutionContext(
        component="CNNFieldEncoder", node_id="cnn", stage_id="train",
        execution_fingerprint="c" * 64,
        inputs={"training_data": ArtifactRef.from_local_file("synthetic-capacity", path, format="npz")},
        payload={"parameters": {
            "input_variables": ["channel_a", "channel_b"], "output_variables": ["target_a", "target_b"],
            "grid_height": grid_size, "grid_width": grid_size, "channels": [4, 8],
            "epochs": 2, "batch_size": batch_size, "seed": 42, "lr": 0.001,
        }},
        runtime=NodeRuntimeResources.from_local_workspace("capacity", workspace, device=device),
    )
    observations = {"peak_bytes": 0, "samples": 0, "error": None}
    stopped = threading.Event()

    def sample():
        while not stopped.is_set():
            try:
                observations["peak_bytes"] = max(observations["peak_bytes"], _directory_bytes(workspace))
                observations["samples"] += 1
            except OSError as exc:
                observations["error"] = str(exc)
                return
            stopped.wait(0.02)

    baseline = _peak_rss_bytes()
    sampler = threading.Thread(target=sample, daemon=True)
    started = time.monotonic()
    sampler.start()
    try:
        result = execute_cnn_field(context)
        if selected.type == "cuda":
            torch.cuda.synchronize(selected)
    finally:
        stopped.set()
        sampler.join(timeout=5)
    if sampler.is_alive() or observations["error"] is not None:
        raise RuntimeError("capacity disk sampling did not finish reliably")
    final_disk = _directory_bytes(workspace)
    return {
        "version": __version__, "python": sys.version.split()[0], "device": device,
        "scope": "single isolated CNN worker; synthetic 48/12/12 samples; 2 epochs; 1 CPU thread",
        "grid_shape": [2, grid_size, grid_size], "batch_size": batch_size,
        "elapsed_seconds": time.monotonic() - started,
        "baseline_peak_rss_bytes": baseline, "process_peak_rss_bytes": _peak_rss_bytes(),
        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(selected) if selected.type == "cuda" else None,
        "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(selected) if selected.type == "cuda" else None,
        "run_disk_sampled_peak_bytes": max(observations["peak_bytes"], final_disk),
        "run_disk_final_bytes": final_disk, "disk_samples": observations["samples"],
        "scratch_cleaned": not list(workspace.glob("cnn-data-*")) and not list(workspace.glob(".cnn-delivery-*")),
        "onnx_bytes": Path(result.artifacts["model"]).stat().st_size,
        "metrics": result.metrics,
        "limitations": "RSS includes imports and mapped pages; CUDA peaks exclude driver/other processes; "
                       "sampled disk can miss transient peaks and excludes input NPZ; not a concurrency gate",
    }


def probe(device="cpu", grid_size=32, batch_size=8, timeout=180.0):
    from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES

    if not isinstance(device, str) or not (device == "cpu" or device == "cuda" or
            (device.startswith("cuda:") and device[5:].isascii() and device[5:].isdigit())):
        raise ValueError("device must be cpu, cuda or cuda:N")
    if type(grid_size) is not int or grid_size < 2:
        raise ValueError("grid_size must be an integer >= 2")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if 72 * (2 * grid_size**2 + 2) * 4 + 6 * 4096 > MAX_UNCOMPRESSED_BYTES:
        raise ValueError("probe exceeds CNN archive budget")
    with tempfile.TemporaryDirectory(prefix="dsnnml-cnn-training-capacity-") as temporary:
        directory = Path(temporary)
        path = directory / "synthetic.npz"
        rng = np.random.default_rng(42)
        arrays = {}
        for split, count in (("train", 48), ("validation", 12), ("test", 12)):
            grids = rng.normal(size=(count, 2, grid_size, grid_size)).astype(np.float32)
            arrays[split + "_grids"] = grids
            arrays[split + "_targets"] = grids.mean(axis=(2, 3))
        np.savez_compressed(path, **arrays)
        del arrays, grids
        completed = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "--dataset", str(path),
             "--workspace", str(directory / "run"), "--device", device,
             "--grid-size", str(grid_size), "--batch-size", str(batch_size)],
            check=True, capture_output=True, text=True, timeout=timeout,
        )
        report = json.loads(completed.stdout)
        if not report["scratch_cleaned"]:
            raise RuntimeError("CNN scratch files survived successful training")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--grid-size", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--dataset", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--workspace", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if args.dataset is None or args.workspace is None:
            parser.error("worker requires dataset and workspace")
        report = _worker(args.dataset, args.workspace, args.device, args.grid_size, args.batch_size)
    else:
        report = probe(args.device, args.grid_size, args.batch_size, args.timeout)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
