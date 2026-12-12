# ruff: noqa: E402, I001
"""Generate the minimal practical Parquet dataset for LSTMBlackbox."""

from __future__ import annotations
import typing as _typing

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.training.data import (
    INPUT_VARIABLES,
    OUTPUT_VARIABLES,
    synth_trajectory_parquet,
)


DEFAULT_OUTPUT_DIR = ROOT / "sample_data" / "minimal_lstm_blackbox"
RECIPE_PATH = ROOT / "configs" / "recipes" / "blackbox_lstm.yaml"
SEQ_LEN = 4
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _column_manifest(frame: pd.DataFrame, name: str, role: str) -> _typing.Dict[str, Any]:
    series = frame[name]
    return {
        "role": role,
        "dtype": str(series.dtype),
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "finite": bool(series.notna().all()),
    }


def generate(output_dir: Path, rows: int, seed: int, segments: int, *, include_candidate: bool = False) -> _typing.Dict[str, Path]:
    if type(rows) is not int or rows < 27:
        raise ValueError(
            "rows must be at least 27 so seq_len=4 produces train, validation "
            "and holdout windows after the 0.70/0.15/0.15 temporal split"
        )
    if type(segments) is not int or segments < 1 or segments > rows:
        raise ValueError("segments must be between 1 and rows")
    if type(seed) is not int or not -(2**63) <= seed < 2**64:
        raise ValueError("seed must be an integer in the torch manual_seed range")
    if type(include_candidate) is not bool:
        raise ValueError("include_candidate must be boolean")

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / "lstm_training_minimal.parquet"
    manifest_path = output_dir / "dataset_manifest.json"
    request_path = output_dir / "production_order.local.json"

    synth_trajectory_parquet(dataset_path, rows, n_segments=segments, seed=seed)
    frame = pd.read_parquet(dataset_path)
    expected_columns = list(INPUT_VARIABLES) + list(OUTPUT_VARIABLES)
    if list(frame.columns) != expected_columns:
        raise RuntimeError(
            f"generated columns {list(frame.columns)} do not match {expected_columns}"
        )
    if len(frame) != rows:
        raise RuntimeError(f"generated row count {len(frame)} does not match {rows}")

    checksum = _sha256(dataset_path)
    n_train = int(rows * TRAIN_RATIO)
    n_validation = int(rows * VALIDATION_RATIO)
    n_holdout = rows - n_train - n_validation

    def windows(split_rows: int) -> int:
        return max(0, 1 + (split_rows - SEQ_LEN) // SEQ_LEN)

    manifest = {
        "schema_version": "1.0",
        "dataset_id": "minimal-lstm-blackbox-v1",
        "contract_id": "timeseries-supervised-v1",
        "purpose": "DSNNML graph-native LSTMBlackbox full-chain smoke test",
        "file": dataset_path.name,
        "bytes": dataset_path.stat().st_size,
        "checksum": "sha256:" + checksum,
        "format": "parquet",
        "generator": {
            "implementation": "dsnnml.training.data.synth_trajectory_parquet",
            "seed": seed,
            "segments": segments,
            "row_order_is_time_order": True,
        },
        "rows": rows,
        "columns": {
            name: _column_manifest(
                frame,
                name,
                "input" if name in INPUT_VARIABLES else "output",
            )
            for name in expected_columns
        },
        "variables": {
            "inputs": list(INPUT_VARIABLES),
            "outputs": list(OUTPUT_VARIABLES),
        },
        "windowing": {"seq_len": SEQ_LEN, "stride": SEQ_LEN},
        "expected_split": {
            "train_rows": n_train,
            "validation_rows": n_validation,
            "holdout_rows": n_holdout,
            "train_windows": windows(n_train),
            "validation_windows": windows(n_validation),
            "holdout_windows": windows(n_holdout),
        },
        "limitations": [
            "Synthetic smoke-test trajectory only; not valid for accuracy or engineering acceptance.",
            "The minimum row count intentionally favors execution speed over model quality.",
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
            "hidden_dims": [8],
            "attention_heads": 1,
            "seq_len": SEQ_LEN,
            "stride": SEQ_LEN,
            "dropout": 0.0,
            "epochs": 2,
            "batch_size": 4,
            "lr": 0.001,
            "early_stopping_patience": 2,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VALIDATION_RATIO,
            "test_ratio": TEST_RATIO,
        }
    )
    artifact = {
        "artifact_id": "minimal-lstm-blackbox-v1",
        "uri": dataset_path.resolve().as_uri(),
        "kind": "dataset",
        "format": "parquet",
        "checksum": "sha256:" + checksum,
        "version": "v1",
        "metadata": {
            "contract_id": "timeseries-supervised-v1",
            "dataset_version": "minimal-lstm-blackbox-v1",
            "input_variables": list(INPUT_VARIABLES),
            "output_variables": list(OUTPUT_VARIABLES),
            "rows": rows,
            "input_columns": len(INPUT_VARIABLES),
            "output_columns": len(OUTPUT_VARIABLES),
            "synthetic": True,
        },
    }
    request = {
        "name": "Minimal LSTMBlackbox smoke test",
        "recipe_snapshot": recipe,
        "data_bindings": {"network.training_data": artifact},
        "acceptance_criteria": [],
        "created_by": "dsnnml-sample-generator",
        "device": "cpu",
        "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-lstm-blackbox-" + checksum[:16],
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
        paths.update(_generate_candidate(output_dir, rows, seed, segments))
    return paths


def _generate_candidate(output_dir, rows, seed, segments):
    """Separate deterministic smoke trajectories; not proof of real data independence."""
    artifacts, paths = {}, {}
    for offset, role in enumerate(("candidate_training", "retention_data", "adaptation_data"), start=1):
        path = output_dir / (role + ".parquet")
        synth_trajectory_parquet(path, rows, n_segments=segments, seed=(seed + offset) % (2**32))
        if role != "retention_data":
            frame = pd.read_parquet(path)
            frame["F"] *= 1.01
            frame["SFC"] *= .98
            frame["T4"] += 5
            frame.to_parquet(path, index=False)
        paths[role] = path
        artifacts[role] = {
            "artifact_id": "minimal-lstm-" + role, "uri": path.resolve().as_uri(),
            "kind": "dataset", "format": "parquet", "checksum": "sha256:" + _sha256(path),
            "metadata": {"contract_id": "timeseries-supervised-v1", "dataset_version": "synthetic-" + role + "-v1",
                         "input_variables": list(INPUT_VARIABLES), "output_variables": list(OUTPUT_VARIABLES),
                         "synthetic": True, "source_independence_verified": False},
        }
    request = {"artifact": artifacts["candidate_training"], "reason": "合成新工况微调冒烟，不作为精度或发布批准",
               "epochs": 2, "batch_size": 4, "lr": .0001, "seed": 42,
               "assessment": {key: artifacts[key] for key in ("retention_data", "adaptation_data")},
               "idempotency_key": "minimal-lstm-candidate-" + _sha256(paths["candidate_training"])[:16]}
    request_path = output_dir / "candidate_request.local.json"
    request_path.write_text(json.dumps(request, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    paths["candidate_request"] = request_path
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rows", type=int, default=27)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--segments", type=int, default=6)
    parser.add_argument("--include-candidate", action="store_true", help="Also generate new-training and two fixed evaluation trajectories plus a candidate request.")
    args = parser.parse_args()
    paths = generate(args.output_dir.resolve(), args.rows, args.seed, args.segments, include_candidate=args.include_candidate)
    for name, path in paths.items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
