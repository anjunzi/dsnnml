"""Generate only tiny synthetic development data; never start a job."""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_temporal import CONTRACT


def sample_parameters(height=3, width=4):
    return {"input_variables": ["temperature", "pressure"], "target_variables": ["next_temperature"],
            "grid_height": height, "grid_width": width, "sequence_length": 2, "stride": 1,
            "sample_period_seconds": 0.5}


def sample_arrays(height=3, width=4):
    times = np.arange(18, dtype=np.float64) * .5
    grids = np.empty((18, 2, height, width), dtype=np.float32)
    pattern = np.arange(height * width, dtype=np.float32).reshape(height, width) / 100
    grids[:, 0] = 20 + times[:, None, None] * .2 + pattern
    grids[:, 1] = 100 + np.sin(times[:, None, None]) + pattern
    return {"grids": grids, "targets": grids[:, 0].mean(axis=(1, 2))[:, None],
            "times": times, "trajectory_ids": np.zeros(18, dtype=np.int64),
            "split": np.array([0] * 8 + [1] * 5 + [2] * 5, dtype=np.uint8)}


def generate(directory, *, height=3, width=4):
    root = Path(directory).resolve()
    data, request = root / "grid_sequence.npz", root / "validation_request.json"
    if data.exists() or request.exists():
        raise FileExistsError("sample output already exists; choose a new directory")
    root.mkdir(parents=True, exist_ok=True)
    with data.open("xb") as stream:
        np.savez_compressed(stream, **sample_arrays(height, width))
    params = sample_parameters(height, width)
    artifact_id = "cnn-temporal-minimal-v1" if (height, width) == (3, 4) else f"cnn-temporal-{height}x{width}-synthetic"
    ref = ArtifactRef.from_local_file(artifact_id, data, kind="dataset", format="npz", version="synthetic-1",
        metadata={"contract_id": CONTRACT, "input_variables": params["input_variables"], "target_variables": params["target_variables"]})
    with request.open("x", encoding="utf-8") as stream:
        json.dump({"artifact": ref.to_dict(), "parameters": params}, stream, ensure_ascii=False, indent=2)
    return request


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    print(generate(parser.parse_args().output_dir))
