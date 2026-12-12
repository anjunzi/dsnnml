# ruff: noqa: E402, I001
"""Generate shared minimal inputs and four orders for reduction and ROM smoke tests."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_reduction_rom"
RECIPE_DIR = ROOT / "configs" / "recipes"
REDUCTION_RECIPES = {
    "pod": ("reduction_pod.yaml", "PODReducer"),
    "dmd": ("reduction_dmd.yaml", "DMDReducer"),
}
ROM_RECIPES = {
    "krylov": ("reduction_krylov.yaml", "KrylovReducer"),
    "balanced_truncation": (
        "reduction_balanced_truncation.yaml",
        "BalancedTruncationReducer",
    ),
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, value: _typing.Dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _snapshot_frame(rows: int) -> pd.DataFrame:
    if rows < 6:
        raise ValueError("snapshot rows must be at least 6 for DMD train/holdout fitting")
    time = np.arange(rows, dtype=np.float64) * 0.1
    modes = np.stack(
        (
            np.exp(-0.12 * time),
            np.exp(-0.04 * time) * np.cos(0.8 * time),
        ),
        axis=1,
    )
    basis = np.asarray([[1.0, 0.2, -0.4, 0.7], [0.1, 0.9, 0.5, -0.3]], dtype=np.float64)
    values = modes @ basis
    return pd.DataFrame(
        values.astype(np.float32), columns=["field_0", "field_1", "field_2", "field_3"]
    )


def _stable_lti(states: int, seed: int) -> _typing.Dict[str, np.ndarray]:
    if states < 5:
        raise ValueError("LTI states must be at least 5 so order=4 is a true reduction")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(states, states))
    a = -(matrix @ matrix.T) - np.eye(states, dtype=np.float64)
    return {
        "A": a,
        "B": rng.normal(size=(states, 1)),
        "C": rng.normal(size=(1, states)),
        "D": np.zeros((1, 1), dtype=np.float64),
    }


def _artifact(
    *, dataset_id: str, path: Path, format_name: str, checksum: str, metadata: _typing.Dict[str, Any]
) -> _typing.Dict[str, Any]:
    return {
        "artifact_id": dataset_id,
        "uri": path.resolve().as_uri(),
        "kind": "dataset",
        "format": format_name,
        "checksum": "sha256:" + checksum,
        "version": "v1",
        "metadata": {**metadata, "synthetic": True},
    }


def _request(
    *,
    key: str,
    component: str,
    recipe_name: str,
    artifact: _typing.Dict[str, Any],
    checksum: str,
) -> _typing.Dict[str, Any]:
    recipe = yaml.safe_load((RECIPE_DIR / recipe_name).read_text(encoding="utf-8"))
    node = recipe["nodes"][0]
    if component in {"PODReducer", "DMDReducer"}:
        node["parameters"].update({"n_modes": 2, "columns": None})
        if component == "DMDReducer":
            node["parameters"]["dt"] = 0.1  # Matches _snapshot_frame's synthetic cadence.
        input_port = "snapshots"
    else:
        node["parameters"].update(
            {
                "order": 4,
                "frequency_min": 0.01,
                "frequency_max": 100.0,
                "frequency_points": 32,
            }
        )
        input_port = "lti_system"
    if component in {"PODReducer", "DMDReducer"}:
        artifact = {**artifact, "metadata": {**artifact["metadata"], "contract_id": "field-snapshots-v1"}}
    else:
        artifact = {**artifact, "metadata": {**artifact["metadata"], "contract_id": "continuous-lti-v1"}}
    return {
        "name": f"Minimal {component} smoke test",
        "recipe_snapshot": recipe,
        "data_bindings": {f"reducer.{input_port}": artifact},
        "acceptance_criteria": [],
        "created_by": "dsnnml-sample-generator",
        "device": "cpu",
        "requested_delivery_format": "bundle",
        "idempotency_key": f"minimal-{key}-contract-v1-{checksum[:16]}",
    }


def generate(output_dir: Path, snapshot_rows: int, states: int, seed: int) -> _typing.Dict[str, Path]:
    # Validate the complete request before overwriting either shared input.
    if type(snapshot_rows) is not int or snapshot_rows < 6:
        raise ValueError("snapshot rows must be at least 6 for DMD train/holdout fitting")
    if type(states) is not int or states < 5:
        raise ValueError("LTI states must be at least 5 so order=4 is a true reduction")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots_path = output_dir / "snapshots_minimal.parquet"
    lti_path = output_dir / "lti_system_minimal.npz"
    manifest_path = output_dir / "dataset_manifest.json"

    snapshots = _snapshot_frame(snapshot_rows)
    snapshots.to_parquet(snapshots_path, index=False)
    matrices = _stable_lti(states, seed)
    np.savez_compressed(lti_path, **matrices)
    snapshot_checksum = _sha256(snapshots_path)
    lti_checksum = _sha256(lti_path)
    snapshot_artifact = _artifact(
        dataset_id="minimal-reduction-snapshots-v1",
        path=snapshots_path,
        format_name="parquet",
        checksum=snapshot_checksum,
        metadata={"rows": snapshot_rows, "columns": list(snapshots.columns)},
    )
    lti_artifact = _artifact(
        dataset_id="minimal-rom-lti-v1",
        path=lti_path,
        format_name="npz",
        checksum=lti_checksum,
        metadata={
            "states": states,
            "inputs": int(matrices["B"].shape[1]),
            "outputs": int(matrices["C"].shape[0]),
            "stable": bool(np.max(np.linalg.eigvals(matrices["A"]).real) < 0.0),
            "strictly_proper": bool(np.allclose(matrices["D"], 0.0)),
        },
    )
    requests: _typing.Dict[str, Path] = {}
    for key, (recipe_name, component) in REDUCTION_RECIPES.items():
        path = output_dir / f"production_order.{key}.local.json"
        _write_json(
            path,
            _request(
                key=key,
                component=component,
                recipe_name=recipe_name,
                artifact=snapshot_artifact,
                checksum=snapshot_checksum,
            ),
        )
        requests[key] = path
    for key, (recipe_name, component) in ROM_RECIPES.items():
        path = output_dir / f"production_order.{key}.local.json"
        _write_json(
            path,
            _request(
                key=key,
                component=component,
                recipe_name=recipe_name,
                artifact=lti_artifact,
                checksum=lti_checksum,
            ),
        )
        requests[key] = path

    manifest = {
        "schema_version": "1.0",
        "dataset_group_id": "minimal-reduction-rom-v1",
        "purpose": "DSNNML standalone POD/DMD/Krylov/balanced-truncation smoke tests",
        "files": {
            snapshots_path.name: {
                "contract_id": "field-snapshots-v1",
                "bytes": snapshots_path.stat().st_size,
                "checksum": "sha256:" + snapshot_checksum,
                "format": "parquet",
                "shape": [snapshot_rows, len(snapshots.columns)],
                "consumers": ["PODReducer", "DMDReducer"],
            },
            lti_path.name: {
                "contract_id": "continuous-lti-v1",
                "bytes": lti_path.stat().st_size,
                "checksum": "sha256:" + lti_checksum,
                "format": "npz",
                "matrices": {name: list(value.shape) for name, value in matrices.items()},
                "consumers": ["KrylovReducer", "BalancedTruncationReducer"],
            },
        },
        "orders": {key: path.name for key, path in requests.items()},
        "generator": {"implementation": __name__, "seed": seed},
        "limitations": [
            "Synthetic smoke-test systems only; not valid for engineering reduction quality acceptance.",
            "Small matrices and snapshot counts intentionally favor execution speed.",
        ],
    }
    _write_json(manifest_path, manifest)
    return {
        "snapshots": snapshots_path,
        "lti_system": lti_path,
        "manifest": manifest_path,
        **{"request_" + key: path for key, path in requests.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--snapshot-rows", type=int, default=12)
    parser.add_argument("--states", type=int, default=8)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    paths = generate(args.output_dir.resolve(), args.snapshot_rows, args.states, args.seed)
    for name, path in paths.items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
