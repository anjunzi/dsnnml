# ruff: noqa: E402, I001
"""Generate the minimal standalone RBFLifter full-chain dataset."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_rbf_reconstruction"
RECIPE_PATH = ROOT / "configs" / "recipes" / "reconstruction_rbf.yaml"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array_manifest(value: np.ndarray, description: str) -> _typing.Dict[str, Any]:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "minimum": float(value.min()),
        "maximum": float(value.max()),
        "finite": bool(np.isfinite(value).all()),
        "description": description,
    }


def _field(phases: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    x = coordinates[:, 0][None, :]
    y = coordinates[:, 1][None, :]
    phase = phases[:, None]
    return np.ascontiguousarray(
        np.sin(np.pi * (x + 0.15 * phase))
        + 0.5 * np.cos(np.pi * (y - 0.1 * phase)),
        dtype=np.float32,
    )


def generate(output_dir: Path, fit_samples: int = 6) -> _typing.Dict[str, Path]:
    if type(fit_samples) is not int or fit_samples < 2:
        raise ValueError("fit_samples must be at least 2")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "rbf_reconstruction_minimal.npz"
    manifest_path = output_dir / "dataset_manifest.json"
    request_path = output_dir / "production_order.local.json"

    source_axis = np.linspace(0.0, 1.0, 3, dtype=np.float32)
    target_axis = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    source_coords = np.asarray(
        [(x, y) for y in source_axis for x in source_axis], dtype=np.float32
    )
    target_coords = np.asarray(
        [(x, y) for y in target_axis for x in target_axis], dtype=np.float32
    )
    fitting = _field(
        np.linspace(0.0, 1.0, fit_samples, dtype=np.float32), source_coords
    )
    validation_phase = np.asarray([0.12, 0.37, 0.82], dtype=np.float32)
    validation_source = _field(validation_phase, source_coords)
    validation_target = _field(validation_phase, target_coords)
    arrays = {
        "source_coords": source_coords,
        "target_coords": target_coords,
        "fit_samples": fitting,
        "validation_source_values": validation_source,
        "validation_target_values": validation_target,
    }
    np.savez_compressed(dataset_path, **arrays)
    checksum = _sha256(dataset_path)
    manifest = {
        "schema_version": "1.0",
        "dataset_id": "minimal-rbf-reconstruction-v1",
        "contract_id": "rbf-interpolation-v1",
        "purpose": "Standalone RBFLifter HTTP production-chain smoke test",
        "file": dataset_path.name,
        "bytes": dataset_path.stat().st_size,
        "checksum": "sha256:" + checksum,
        "format": "npz",
        "arrays": {
            name: _array_manifest(value, description)
            for (name, value), description in zip(
                arrays.items(),
                (
                    "Nine source-grid coordinates.",
                    "Twenty-five target-grid coordinates.",
                    "Source-grid observations used only to select the RBF shape parameter.",
                    "Independent source-grid values used for validation.",
                    "Independent target-grid truth used for validation.",
                ),
            )
        },
        "limitations": [
            "Synthetic smoke-test field only; not valid for engineering acceptance.",
            "The grid and sample count intentionally favor execution speed.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    artifact = {
        "artifact_id": manifest["dataset_id"],
        "uri": dataset_path.resolve().as_uri(),
        "kind": "dataset",
        "format": "npz",
        "checksum": manifest["checksum"],
        "version": "v1",
        "metadata": {"synthetic": True, "source_points": 9, "target_points": 25},
    }
    request = {
        "name": "Minimal standalone RBFLifter smoke test",
        "recipe_snapshot": recipe,
        "data_bindings": {"lifter.interpolation_data": artifact},
        "acceptance_criteria": [{"criterion_id": "relative_l2", "metric": "relative_l2", "operator": "lte", "threshold": 0.25, "scope": "end_to_end", "unit": "1", "required": True}],
        "created_by": "dsnnml-sample-generator",
        "device": "cpu",
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-rbf-" + checksum[:16],
    }
    request_path.write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {"dataset": dataset_path, "manifest": manifest_path, "request": request_path}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fit-samples", type=int, default=6)
    args = parser.parse_args()
    for name, path in generate(args.output_dir.resolve(), args.fit_samples).items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
