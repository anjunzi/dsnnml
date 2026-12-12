# ruff: noqa: E402, I001
"""Generate a minimal dataset for the fixed POD+LSTM+RBF FieldSurrogate."""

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

DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_field_surrogate"
RECIPE_PATH = ROOT / "configs" / "recipes" / "field_surrogate_pod_lstm_rbf.yaml"
SEQ_LEN = 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _array_manifest(value: np.ndarray, description: str) -> _typing.Dict[str, Any]:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "minimum": float(value.min()),
        "maximum": float(value.max()),
        "finite": bool(np.isfinite(value).all()),
        "description": description,
    }


def _field(conditions: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    time = np.arange(conditions.shape[0], dtype=np.float32)[:, None]
    x = coordinates[:, 0][None, :]
    y = coordinates[:, 1][None, :]
    values = (
        conditions[:, 0:1] * (1.0 + 0.35 * x)
        + conditions[:, 1:2] * (0.5 + 0.25 * y)
        + conditions[:, 2:3] * (x - y)
        + 0.04 * np.sin(0.4 * time + 1.7 * x + 0.9 * y)
    )
    return np.ascontiguousarray(values, dtype=np.float32)


def generate(output_dir: Path, samples: int, seed: int) -> _typing.Dict[str, Path]:
    if type(samples) is not int or samples < 14:
        raise ValueError(
            "samples must be at least 14 so the 0.70/0.15/0.15 temporal split "
            "contains seq_len=2 rows in every partition"
        )
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "field_surrogate_training_minimal.npz"
    manifest_path = output_dir / "dataset_manifest.json"
    request_path = output_dir / "production_order.local.json"

    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    conditions = np.stack(
        (
            0.8 + 0.25 * np.sin(2.0 * np.pi * time),
            0.4 + 0.20 * np.cos(2.0 * np.pi * time),
            time + rng.normal(0.0, 0.005, samples).astype(np.float32),
        ),
        axis=1,
    ).astype(np.float32)
    coarse_coords = np.asarray(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    dense_axis = np.linspace(0.0, 1.0, 3, dtype=np.float32)
    dense_coords = np.asarray([(x, y) for y in dense_axis for x in dense_axis], dtype=np.float32)
    coarse_fields = _field(conditions, coarse_coords)
    dense_fields = _field(conditions, dense_coords)
    np.savez_compressed(
        dataset_path,
        conditions=conditions,
        coarse_fields=coarse_fields,
        dense_fields=dense_fields,
        coarse_coords=coarse_coords,
        dense_coords=dense_coords,
    )
    checksum = _sha256(dataset_path)
    n_train = int(samples * 0.70)
    n_validation = int(samples * 0.15)
    n_holdout = samples - n_train - n_validation
    arrays = {
        "conditions": _array_manifest(conditions, "Three temporal operating conditions."),
        "coarse_fields": _array_manifest(
            coarse_fields, "One scalar field sampled on four coarse nodes."
        ),
        "dense_fields": _array_manifest(
            dense_fields, "The same scalar field sampled on a 3x3 dense grid."
        ),
        "coarse_coords": _array_manifest(coarse_coords, "Four 2D coarse coordinates."),
        "dense_coords": _array_manifest(dense_coords, "Nine 2D dense coordinates."),
    }
    manifest = {
        "schema_version": "1.0",
        "dataset_id": "minimal-field-surrogate-v1",
        "contract_id": "temporal-field-surrogate-v1",
        "purpose": "DSNNML fixed POD+LSTM+RBF FieldSurrogate full-chain smoke test",
        "file": dataset_path.name,
        "bytes": dataset_path.stat().st_size,
        "checksum": "sha256:" + checksum,
        "format": "npz",
        "generator": {"implementation": __name__, "seed": seed},
        "samples": samples,
        "n_variables": 1,
        "arrays": arrays,
        "windowing": {"seq_len": SEQ_LEN, "stride": 1},
        "expected_split": {
            "train": n_train,
            "validation": n_validation,
            "holdout": n_holdout,
        },
        "limitations": [
            "Synthetic smoke-test field only; not valid for accuracy or engineering acceptance.",
            "The minimum sample count intentionally favors execution speed over model quality.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    surrogate = recipe["nodes"][0]
    surrogate["parameters"].update(
        {
            "n_modes": 2,
            "hidden_dims": [8],
            "seq_len": SEQ_LEN,
            "stride": 1,
            "dropout": 0.0,
            "epochs": 2,
            "lr": 0.001,
            "batch_size": 2,
        }
    )
    artifact = {
        "artifact_id": "minimal-field-surrogate-v1",
        "uri": dataset_path.resolve().as_uri(),
        "kind": "dataset",
        "format": "npz",
        "checksum": "sha256:" + checksum,
        "version": "v1",
        "metadata": {
            "contract_id": "temporal-field-surrogate-v1",
            "samples": samples,
            "condition_columns": conditions.shape[1],
            "coarse_nodes": coarse_coords.shape[0],
            "dense_nodes": dense_coords.shape[0],
            "synthetic": True,
        },
    }
    request = {
        "name": "Minimal fixed FieldSurrogate smoke test",
        "recipe_snapshot": recipe,
        "data_bindings": {"surrogate.training_data": artifact},
        "acceptance_criteria": [],
        "created_by": "dsnnml-sample-generator",
        "device": "cpu",
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-field-surrogate-contract-v1-" + checksum[:16],
    }
    request_path.write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"dataset": dataset_path, "manifest": manifest_path, "request": request_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples", type=int, default=14)
    parser.add_argument("--seed", type=int, default=41)
    args = parser.parse_args()
    for name, path in generate(args.output_dir.resolve(), args.samples, args.seed).items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
