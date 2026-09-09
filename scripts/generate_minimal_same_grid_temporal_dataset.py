"""Generate the reproducible synthetic same-grid temporal API fixture."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsnnml.domain.artifacts import ArtifactRef  # noqa: E402


def generate(directory):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    times = np.arange(40, dtype=np.float64) * 0.1
    fields = np.stack([np.sin(times), np.cos(times), times * 0.1], axis=1)[:, :, None].astype(np.float32)
    path = directory / "snapshots_minimal.npz"
    np.savez(path, times=times, snapshots=fields)
    graph = yaml.safe_load((ROOT / "configs/recipes/same_grid_temporal_staged.yaml").read_text(encoding="utf-8"))
    artifact = ArtifactRef.from_local_file("minimal-same-grid-temporal-v1", path, format="npz", kind="dataset",
                                          metadata={"contract_id": "same-grid-temporal-v1", "variable_units": {"pressure": "1"}})
    request = {"name": "Synthetic same-grid temporal test", "recipe_snapshot": graph,
               "data_bindings": {"pod.snapshots": artifact.to_dict()}, "device": "cpu", "requested_delivery_format": "onnx"}
    (directory / "production_order.local.json").write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"path": str(path), "size_bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "sample_data/minimal_same_grid_temporal")
    print(json.dumps(generate(parser.parse_args().output_dir), indent=2))
