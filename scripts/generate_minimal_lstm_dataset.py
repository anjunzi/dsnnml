# ruff: noqa: E402, I001
"""Generate the minimal practical Parquet dataset for LSTMBlackbox."""

from __future__ import annotations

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


def _column_manifest(frame: pd.DataFrame, name: str, role: str) -> dict[str, Any]:
    series = frame[name]
    return {
        "role": role,
        "dtype": str(series.dtype),
        "minimum": float(series.min()),
        "maximum": float(series.max()),
        "finite": bool(series.notna().all()),
    }


def generate(output_dir: Path, rows: int, seed: int, segments: int) -> dict[str, Path]:
    if rows < 27:
        raise ValueError(
            "rows must be at least 27 so seq_len=4 produces train, validation "
            "and holdout windows after the 0.70/0.15/0.15 temporal split"
        )
    if segments < 1 or segments > rows:
        raise ValueError("segments must be between 1 and rows")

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
        "acceptance_criteria": {},
        "created_by": "dsnnml-sample-generator",
        "device": "cpu",
        "overrides": {
            "seq_len": SEQ_LEN,
            "stride": SEQ_LEN,
            "epochs": 2,
            "batch_size": 4,
            "export_onnx": True,
            "simplify": False,
            "fmu_check": False,
        },
        "requested_delivery_format": "onnx",
        "idempotency_key": "minimal-lstm-blackbox-" + checksum[:16],
    }
    request_path.write_text(
        json.dumps(request, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "dataset": dataset_path,
        "manifest": manifest_path,
        "request": request_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--rows", type=int, default=27)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--segments", type=int, default=6)
    args = parser.parse_args()
    paths = generate(args.output_dir.resolve(), args.rows, args.seed, args.segments)
    for name, path in paths.items():
        print(f"{name}={path.resolve()}")


if __name__ == "__main__":
    main()
