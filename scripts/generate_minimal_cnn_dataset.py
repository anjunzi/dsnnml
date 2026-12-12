# ruff: noqa: E402, I001
"""Generate tiny physical-value grids for CNNFieldEncoder full-chain smoke tests."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.service.dataset_validation import validate_dataset_artifact
from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES, load_cnn_dataset

DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_cnn_field"
INPUTS = ["temperature", "pressure"]
OUTPUTS = ["mean_temperature", "mean_pressure"]
VARIABLE_UNITS = {
    "temperature": "K", "pressure": "Pa", "mean_temperature": "K", "mean_pressure": "Pa",
}


def _write_json(path: Path, value: _typing.Dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _grids(rng, count: int, grid_size: int = 8) -> np.ndarray:
    """Independent synthetic samples; channels deliberately have different units/scales."""
    y, x = np.meshgrid(np.linspace(0, 1, grid_size), np.linspace(0, 1, grid_size), indexing="ij")
    spatial = np.sin(2 * np.pi * x) + 0.5 * np.cos(2 * np.pi * y)
    offsets = rng.uniform(-1, 1, size=(count, 2, 1, 1))
    noise = rng.normal(0, 0.025, size=(count, 2, grid_size, grid_size))
    units_scale = np.array([20.0, 10000.0])[None, :, None, None]
    baseline = np.array([300.0, 100000.0])[None, :, None, None]
    return (baseline + units_scale * (offsets + 0.1 * spatial + noise)).astype(np.float32)


def generate(output_dir: Path, seed: int = 42, *, grid_size: int = 8, batch_size: int = 8,
             checkpoint_interval_batches: int = 0) -> _typing.Dict[str, Path]:
    """Create independently drawn 24 train, 8 validation and 8 holdout grid/target pairs."""
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if type(grid_size) is not int or not 2 <= grid_size <= 256:
        raise ValueError("grid_size must be an integer in [2, 256]")
    if type(batch_size) is not int or not 1 <= batch_size <= 24:
        raise ValueError("batch_size must be an integer in [1, 24]")
    if type(checkpoint_interval_batches) is not int or checkpoint_interval_batches < 0:
        raise ValueError("checkpoint_interval_batches must be a nonnegative integer")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "cnn_grids_minimal.npz"
    manifest_path = output_dir / "dataset_manifest.json"
    request_path = output_dir / "production_order.local.json"
    validation_path = output_dir / "validation_report.json"
    rng = np.random.default_rng(seed)
    arrays = {}
    for split, count in (("train", 24), ("validation", 8), ("test", 8)):
        grids = _grids(rng, count, grid_size)
        arrays[split + "_grids"] = grids
        arrays[split + "_targets"] = grids.mean(axis=(2, 3), dtype=np.float64).astype(np.float32)
    np.savez_compressed(dataset_path, **arrays)
    checksum = "sha256:" + hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    parameters = {
        "input_variables": list(INPUTS), "output_variables": list(OUTPUTS),
        "grid_height": grid_size, "grid_width": grid_size, "channels": [4, 8], "kernel_size": 3,
        "epochs": 2, "batch_size": batch_size, "lr": 0.001, "seed": seed,
    }
    if checkpoint_interval_batches:
        parameters["checkpoint_interval_batches"] = checkpoint_interval_batches
    load_cnn_dataset(dataset_path, parameters)
    artifact = {
        "artifact_id": "minimal-cnn-field-v1", "uri": dataset_path.resolve().as_uri(),
        "kind": "dataset", "format": "npz", "checksum": checksum, "version": "v1",
        "metadata": {"contract_id": "grid-supervised-v1", "synthetic": True,
                     "variable_units": dict(VARIABLE_UNITS), "dataset_version": "v1"},
    }
    report = validate_dataset_artifact("grid-supervised-v1", artifact, parameters)
    if not report.valid:
        raise RuntimeError(f"generated dataset failed preflight: {report.to_dict()}")
    _write_json(validation_path, report.to_dict())
    manifest = {
        "schema_version": "1.0", "dataset_id": "minimal-cnn-field-v1",
        "contract_id": "grid-supervised-v1", "synthetic": True,
        "purpose": "DSNNML CNN global-vector grid regression full-chain smoke test",
        "file": dataset_path.name, "bytes": dataset_path.stat().st_size,
        "checksum": checksum, "format": "npz",
        "generator": {"implementation": "scripts.generate_minimal_cnn_dataset", "seed": seed,
                      "grid_size": grid_size, "batch_size": batch_size},
        "arrays": {
            name: {"shape": list(value.shape), "dtype": str(value.dtype),
                   "minimum": float(value.min()), "maximum": float(value.max()),
                   "finite": bool(np.isfinite(value).all())}
            for name, value in arrays.items()
        },
        "variables": {"inputs": list(INPUTS), "outputs": list(OUTPUTS),
                      "variable_units": dict(VARIABLE_UNITS)},
        "grid": {"axis_order": ["sample", "channel", "height", "width"],
                 "grid_height": grid_size, "grid_width": grid_size,
                 "target_axis_order": ["sample", "output"],
                 "orientation": "height=y and width=x, both increasing over synthetic [0,1]"},
        "split_samples": {"train": 24, "validation": 8, "test": 8},
        "split_provenance": "Independent synthetic samples; no source observation is reused",
        "target_definition": "For each sample/channel, arithmetic spatial mean over H and W",
        "max_uncompressed_bytes": MAX_UNCOMPRESSED_BYTES,
        "limitations": [
            "Synthetic smoke-test data only; not valid for quality or engineering acceptance.",
            "Targets are per-sample global vectors, not dense output fields or segmentation.",
            "Two training epochs only verify execution, model-card and ONNX delivery paths.",
            "Preflight cannot prove real-data source independence, grid orientation or physical units.",
            "The 256 MiB archive budget is not a training RSS or GPU memory guarantee.",
        ],
    }
    _write_json(manifest_path, manifest)
    recipe = {
        "schema_version": "1.0", "graph_id": "cnn-grid-regression-v1",
        "name": "CNN 规则网格全局向量回归", "training_mode": "staged",
        "nodes": [{"node_id": "cnn", "component": "CNNFieldEncoder",
                   "kind": "neural_network", "trainable": True,
                   "input_ports": ["training_data"], "output_ports": ["predictions"],
                   "parameters": parameters}],
        "output_node": "cnn",
        "metadata": {"scenario": "grid_regression", "delivery_type": "grid_regression_model",
                     "dataset_contract": "grid-supervised-v1",
                     "note": "独立规则网格输入、全局向量输出；合成样例仅验收链路。"},
    }
    request = {
        "name": "Minimal CNN grid regression smoke test", "recipe_snapshot": recipe,
        "data_bindings": {"cnn.training_data": artifact}, "acceptance_criteria": [],
        "created_by": "dsnnml-sample-generator", "device": "cpu",
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-cnn-field-" + checksum.split(":")[1][:16],
    }
    _write_json(request_path, request)
    return {"dataset": dataset_path, "manifest": manifest_path, "request": request_path,
            "validation": validation_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--grid-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--checkpoint-interval-batches", type=int, default=0)
    args = parser.parse_args()
    for name, path in generate(args.output_dir.resolve(), args.seed,
                               grid_size=args.grid_size, batch_size=args.batch_size,
                               checkpoint_interval_batches=args.checkpoint_interval_batches).items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
