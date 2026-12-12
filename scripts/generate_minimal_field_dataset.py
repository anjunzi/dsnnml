# ruff: noqa: E402, I001
"""Generate the smallest practical dataset for the explicit field-model chain.

The generated request runs PODReducer -> GNNTopologyModel -> PODDecoder through
the production-order HTTP contract.  It intentionally uses the package's
canonical synthetic distortion generator so topology and column ordering stay
identical to production code and tests.
"""

from __future__ import annotations
import typing as _typing

import argparse
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.training.distortion_data import synth_cond_field


DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_field_chain"
RECIPE_PATH = ROOT / "configs" / "recipes" / "field_surrogate_staged.yaml"
SMOKE_ACCEPTANCE_CRITERIA = [
    {"criterion_id": "r2_min", "metric": "r2", "operator": "gte", "threshold": -1000000.0, "scope": "end_to_end", "unit": "1", "required": True},
    {"criterion_id": "relative_l2_max", "metric": "relative_l2", "operator": "lte", "threshold": 1000000.0, "scope": "end_to_end", "unit": "1", "required": True},
    {"criterion_id": "mass_residual_max", "metric": "mass_residual", "operator": "lte", "threshold": 0.001, "scope": "end_to_end", "unit": "1", "required": True},
    {"criterion_id": "momentum_residual_max", "metric": "momentum_residual", "operator": "lte", "threshold": 1.0, "scope": "end_to_end", "unit": "1", "required": True},
]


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
        "description": description,
    }


def generate(output_dir: Path, samples: int, seed: int, noise: float, *, include_candidate: bool = False) -> _typing.Dict[str, Path]:
    if type(samples) is not int or samples < 7:
        raise ValueError(
            "samples must be at least 7 so the 0.70/0.15/0.15 split retains "
            "training, validation and holdout rows"
        )
    if type(noise) not in (int, float) or not math.isfinite(noise) or noise < 0.0:
        raise ValueError("noise must be finite and non-negative")
    if type(include_candidate) is not bool:
        raise ValueError("include_candidate must be boolean")
    if type(seed) is not int or not -(2**63) <= seed < 2**64 - (3 if include_candidate else 0):
        raise ValueError("seed and candidate offsets must be in the torch manual_seed range")

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "field_training_minimal.npz"
    manifest_path = output_dir / "dataset_manifest.json"
    request_path = output_dir / "production_order.local.json"

    conditions_tensor, fields_tensor = synth_cond_field(
        samples,
        n_rings=2,
        n_sectors=4,
        noise=noise,
        seed=seed,
        deviation=True,
    )
    conditions = np.ascontiguousarray(conditions_tensor.numpy(), dtype=np.float32)
    fields = np.ascontiguousarray(fields_tensor.numpy(), dtype=np.float32)
    np.savez_compressed(dataset_path, conditions=conditions, fields=fields)

    checksum = _sha256(dataset_path)
    n_train = int(samples * 0.70)
    n_validation = int(samples * 0.15)
    n_holdout = samples - n_train - n_validation
    manifest = {
        "schema_version": "1.0",
        "dataset_id": "minimal-field-chain-v1",
        "contract_id": "annulus-field-pairs-v1",
        "purpose": "DSNNML explicit PODReducer -> GNNTopologyModel -> PODDecoder full-chain smoke test",
        "file": dataset_path.name,
        "bytes": dataset_path.stat().st_size,
        "checksum": "sha256:" + checksum,
        "generator": {
            "implementation": "dsnnml.training.distortion_data.synth_cond_field",
            "seed": seed,
            "noise": noise,
            "deviation": True,
        },
        "topology": {"n_rings": 2, "n_sectors": 4, "n_vars": 1},
        "variables": {
            "conditions": [
                "baffle_position_x",
                "baffle_opening_theta",
                "DPCP",
                "DPTOT",
            ],
            "fields": ["distortion_field_reconstructed"],
        },
        "arrays": {
            "conditions": _array_manifest(
                conditions,
                "Rows of four global inlet/baffle conditions.",
            ),
            "fields": _array_manifest(
                fields,
                "Area-weighted-zero distortion field; columns follow ring-major, sector-minor order.",
            ),
        },
        "expected_split": {
            "train": n_train,
            "validation": n_validation,
            "holdout": n_holdout,
            "seed": 42,
        },
        "smoke_acceptance_criteria": SMOKE_ACCEPTANCE_CRITERIA,
        "limitations": [
            "Synthetic smoke-test data only; not valid for accuracy or engineering acceptance.",
            "Small sample count intentionally favors execution speed over model quality.",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    recipe = yaml.safe_load(RECIPE_PATH.read_text(encoding="utf-8"))
    network = next(node for node in recipe["nodes"] if node["node_id"] == "network")
    network["parameters"].update(
        {
            "n_rings": 2,
            "n_sectors": 4,
            "n_vars": 1,
            "hidden_dim": 8,
            "n_layers": 1,
            "dropout": 0.0,
            "epochs": 2,
            "early_stopping_patience": 2,
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "split_seed": 42,
        }
    )
    artifact = {
        "artifact_id": "minimal-field-chain-v1",
        "uri": dataset_path.resolve().as_uri(),
        "kind": "dataset",
        "format": "npz",
        "checksum": "sha256:" + checksum,
        "version": "v1",
        "metadata": {
            "rows": samples,
            "condition_columns": 4,
            "field_columns": 8,
            "contract_id": "annulus-field-pairs-v1",
            "synthetic": True,
        },
    }
    request = {
        "name": "Minimal explicit field chain smoke test",
        "recipe_snapshot": recipe,
        "data_bindings": {
            "pod.snapshots": artifact,
            "network.conditions": artifact,
        },
        "acceptance_criteria": SMOKE_ACCEPTANCE_CRITERIA,
        "created_by": "dsnnml-sample-generator",
        "device": "cpu",
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-field-chain-contract-v1-" + checksum[:16],
    }
    request_path.write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    paths = {
        "dataset": dataset_path,
        "manifest": manifest_path,
        "request": request_path,
    }
    if include_candidate:
        from dsnnml.domain.artifacts import ArtifactRef

        # Preserve the ordinary PINN example; candidate scope gets its own parent.
        parent = copy.deepcopy(request)
        parent["recipe_snapshot"]["nodes"] = [node for node in parent["recipe_snapshot"]["nodes"] if node["component"] != "PINNConstraint"]
        parent["acceptance_criteria"] = copy.deepcopy(SMOKE_ACCEPTANCE_CRITERIA[:2])
        parent["idempotency_key"] += "-candidate-parent"
        parent["name"] = "Synthetic fixed-POD GNN candidate parent (no PINN)"
        refs = {}
        for offset, role in enumerate(("new_training", "retention_data", "adaptation_data"), 1):
            cond, field = synth_cond_field(samples, n_rings=2, n_sectors=4, noise=noise, seed=seed + offset,
                                           deviation=True)
            path = output_dir / (role + ".npz")
            np.savez_compressed(path, conditions=np.ascontiguousarray(cond.numpy(), dtype=np.float32),
                                fields=np.ascontiguousarray(field.numpy(), dtype=np.float32))
            refs[role] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz", metadata={
                "contract_id": "annulus-field-pairs-v1", "dataset_version": "synthetic-field-v1-" + role,
                "condition_variables": network["parameters"]["condition_variables"],
                "field_variables": network["parameters"]["field_variables"],
                "topology": {"n_rings": 2, "n_sectors": 4, "n_vars": 1},
                "synthetic": True, "source_independence_verified": False,
            }).to_dict()
            paths[role] = path
        candidate = {"artifact": refs.pop("new_training"), "assessment": refs,
                     "reason": "模拟新增场工况，只验证冻结 POD 候选链路，不作为精度或发布依据",
                     "epochs": 2, "batch_size": 4, "lr": .0001, "seed": 42}
        for key, filename, payload in (("candidate_parent_request", "candidate_parent.local.json", parent),
                                        ("candidate_request", "candidate_request.local.json", candidate)):
            path = output_dir / filename
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            paths[key] = path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--noise", type=float, default=0.01)
    parser.add_argument("--include-candidate", action="store_true", help="also create a separate no-PINN parent and fixed assessment datasets")
    args = parser.parse_args()
    paths = generate(args.output_dir.resolve(), args.samples, args.seed, args.noise, include_candidate=args.include_candidate)
    for name, path in paths.items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
