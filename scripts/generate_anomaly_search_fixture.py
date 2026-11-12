"""Generate a tiny five-array search fixture and preflight report; never train."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.generate_minimal_anomaly_dataset import SENSORS, SEQ_LEN, _arrays, _normal_windows


def generate(output_dir):
    from dsnnml.service.dataset_validation import validate_dataset_artifact

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    arrays = _arrays(np.random.default_rng(42))
    arrays["validation_windows"] = _normal_windows(np.random.default_rng(314), 4)
    path = output_dir / "data.npz"
    if path.exists():
        raise FileExistsError("use a new fixture directory; existing data is not overwritten")
    np.savez_compressed(path, **arrays)
    artifact = dict(artifact_id="minimal-transformer-search-v1", version="v1", kind="dataset", format="npz",
        uri=path.resolve().as_uri(), checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
        metadata={"contract_id": "window-anomaly-search-v1", "synthetic": True})
    report = validate_dataset_artifact("window-anomaly-search-v1", artifact,
                                       {"seq_len": SEQ_LEN, "sensor_variables": SENSORS})
    if not report.valid:
        raise ValueError("generated search fixture failed preflight")
    (output_dir / "validation_report.json").write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return dict(artifact=artifact, size_bytes=path.stat().st_size,
                shapes={name: list(value.shape) for name, value in arrays.items()},
                validation=report.to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.output_dir), ensure_ascii=False, indent=2))
