"""Five-array anomaly search preflight sample. Never submit, train or overwrite."""

import argparse
import json
from pathlib import Path

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from scripts.generate_minimal_anomaly_dataset import SENSORS, _arrays, _normal_windows


def generate(directory):
    root = Path(directory).resolve()
    root.mkdir(parents=True, exist_ok=False)
    # Validation is independently generated, never borrowed from calibration/test.
    values = _arrays(np.random.default_rng(184))
    values["validation_windows"] = _normal_windows(np.random.default_rng(185), 8)
    data = root / "anomaly_search.npz"
    with data.open("xb") as stream:
        np.savez_compressed(stream, **values)
    artifact = ArtifactRef.from_local_file("synthetic-anomaly-search", data, kind="dataset", format="npz",
        version="synthetic-1", metadata={"contract_id": "window-anomaly-search-v1", "synthetic": True,
            "source_independence_verified": False})
    body = {"contract_id": "window-anomaly-search-v1", "artifact": artifact.to_dict(),
            "parameters": {"seq_len": 8, "sensor_variables": SENSORS}}
    with (root / "validation_request.json").open("x", encoding="utf-8") as stream:
        json.dump(body, stream, ensure_ascii=False, indent=2)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    print(generate(parser.parse_args().output_dir))
