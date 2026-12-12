# ruff: noqa: E402, I001
"""Generate independent synthetic windows for TransformerAnomalyDetector smoke tests."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.service.dataset_validation import validate_dataset_artifact
from dsnnml.training.anomaly_data import load_anomaly_dataset

DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_transformer_anomaly"
RECIPE_PATH = ROOT / "configs" / "recipes" / "transformer_anomaly.yaml"
SEQ_LEN = 8
SENSORS = ["sensor_1", "sensor_2", "sensor_3"]


def _write_json(path: Path, value: _typing.Dict[str, Any]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _normal_windows(rng, count: int) -> np.ndarray:
    time = np.arange(SEQ_LEN, dtype=np.float64)[None, :, None] * 0.1
    phase = rng.uniform(-0.15, 0.15, size=(count, 1, 3))
    frequency = np.array([1.0, 1.2, 0.8])[None, None, :]
    amplitude = rng.uniform(0.8, 1.2, size=(count, 1, 3))
    noise = rng.normal(0.0, 0.025, size=(count, SEQ_LEN, 3))
    return (amplitude * np.sin(2 * np.pi * frequency * time + phase) + noise).astype(np.float32)


def _arrays(rng, shift=0.0):
    arrays = {
        "train_windows": _normal_windows(rng, 16) + np.float32(shift),
        "calibration_windows": _normal_windows(rng, 8) + np.float32(shift),
        "test_windows": _normal_windows(rng, 8) + np.float32(shift),
        "test_labels": np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int64),
    }
    for index in (1, 3, 5, 7):
        arrays["test_windows"][index, 3:5, index % 3] += 5.0 + index * 0.1
    return arrays


def generate(output_dir: Path, seed: int = 42, *, include_candidate: bool = False) -> _typing.Dict[str, Path]:
    """Create 16 normal training, 8 normal calibration and 8 mixed test windows."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if type(include_candidate) is not bool:
        raise ValueError("include_candidate must be boolean")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "anomaly_windows_minimal.npz"
    manifest_path = output_dir / "dataset_manifest.json"
    request_path = output_dir / "production_order.local.json"
    validation_path = output_dir / "validation_report.json"

    # Each split is generated independently; no window or source observation is reused.
    rng = np.random.default_rng(seed)
    arrays = _arrays(rng)
    np.savez_compressed(dataset_path, **arrays)
    checksum = "sha256:" + hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    parameters = {
        "sensor_variables": list(SENSORS), "seq_len": SEQ_LEN,
        "d_model": 8, "n_heads": 2, "n_layers": 1, "ffn_dim": 16,
        "dropout": 0.0, "epochs": 2, "batch_size": 8, "lr": 0.001,
        "threshold_quantile": 0.95, "seed": seed,
    }
    load_anomaly_dataset(dataset_path, parameters)
    artifact = {
        "artifact_id": "minimal-transformer-anomaly-v1",
        "uri": dataset_path.resolve().as_uri(),
        "kind": "dataset", "format": "npz", "checksum": checksum, "version": "v1",
        "metadata": {"contract_id": "window-anomaly-v1", "synthetic": True},
    }
    report = validate_dataset_artifact("window-anomaly-v1", artifact, parameters)
    if not report.valid:
        raise RuntimeError(f"generated dataset failed preflight: {report.to_dict()}")
    _write_json(validation_path, report.to_dict())

    manifest = {
        "schema_version": "1.0", "dataset_id": "minimal-transformer-anomaly-v1",
        "contract_id": "window-anomaly-v1",
        "purpose": "DSNNML offline Transformer anomaly detector full-chain smoke test",
        "file": dataset_path.name, "bytes": dataset_path.stat().st_size,
        "checksum": checksum, "format": "npz", "synthetic": True,
        "generator": {"implementation": "scripts.generate_minimal_anomaly_dataset", "seed": seed},
        "arrays": {
            name: {
                "shape": list(value.shape), "dtype": str(value.dtype),
                "minimum": float(value.min()), "maximum": float(value.max()),
                "finite": bool(np.isfinite(value).all()),
            }
            for name, value in arrays.items()
        },
        "variables": {"inputs": list(SENSORS), "variable_units": {name: "1" for name in SENSORS}},
        "windowing": {"seq_len": SEQ_LEN, "sample_interval_seconds": 0.1,
                      "axis_order": ["sample", "time", "sensor"]},
        "split_windows": {"train": 16, "calibration": 8, "test": 8},
        "test_label_counts": {"normal": 4, "anomalous": 4},
        "split_provenance": {
            "method": "Independent synthetic windows with no shared source observations",
            "train_and_calibration_normal": True,
            "test_anomalies": "Positive spikes in two time steps of one sensor in labelled windows",
        },
        "limitations": [
            "Synthetic smoke-test data only; not valid for quality or engineering acceptance.",
            "Training and normal-only calibration are separate from the labelled holdout.",
            "The tiny calibration set cannot support a reliable operational false-alarm estimate.",
            "Structural preflight cannot establish real-data normality, provenance or independence.",
        ],
    }
    _write_json(manifest_path, manifest)
    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    detector = next(node for node in recipe["nodes"] if node["component"] == "TransformerAnomalyDetector")
    detector["parameters"].update(parameters)
    request = {
        "name": "Minimal Transformer anomaly smoke test", "recipe_snapshot": recipe,
        "data_bindings": {f"{detector['node_id']}.training_data": artifact},
        "acceptance_criteria": [], "created_by": "dsnnml-sample-generator", "device": "cpu",
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-transformer-anomaly-" + checksum.split(":")[1][:16],
    }
    _write_json(request_path, request)
    paths = {"dataset": dataset_path, "manifest": manifest_path, "request": request_path,
             "validation": validation_path}
    if include_candidate:
        from dsnnml.domain.artifacts import ArtifactRef

        refs = {}
        for role, shift in (("new_training", .1), ("retention_data", 0.), ("adaptation_data", .1)):
            path = output_dir / (role + ".npz")
            np.savez_compressed(path, **_arrays(rng, shift))
            load_anomaly_dataset(path, parameters)
            refs[role] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz", metadata={
                "contract_id": "window-anomaly-v1", "dataset_version": "synthetic-v1-" + role,
                "sensor_variables": list(SENSORS), "synthetic": True,
                "source_independence_verified": False,
            }).to_dict()
            paths[role] = path
        candidate = {"artifact": refs.pop("new_training"), "assessment": refs,
                     "reason": "模拟新增正常工况，仅验证链路，不作为精度或发布依据",
                     "epochs": 2, "batch_size": 8, "lr": .0001, "seed": 42}
        path = output_dir / "candidate_request.local.json"
        _write_json(path, candidate)
        paths["candidate_request"] = path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-candidate", action="store_true")
    args = parser.parse_args()
    for name, path in generate(args.output_dir.resolve(), args.seed, include_candidate=args.include_candidate).items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
