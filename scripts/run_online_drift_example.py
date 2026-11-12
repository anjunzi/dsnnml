"""Minimal read-only drift HTTP example; refuses existing output directories.

python -m scripts.run_online_drift_example --output-dir NEW_DIRECTORY
Uses TestClient and real isolated computation, no listening port or training.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- preload before service/torch on Windows Python 3.8
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.online_drift_contracts import WINDOW_CONTRACT


def run(output):
    root = Path(output).absolute()
    root.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (root / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

    references = {}
    for role, values, start in (("reference", [0., 0.], 0), ("current", [1., 1.], 2)):
        path = root / (role + ".npz")
        np.savez(path, inputs=np.array(values).reshape(2, 1), times_seconds=np.array([start, start + 1]))
        references[role] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz",
            version="synthetic-1", metadata={"contract_id": WINDOW_CONTRACT, "window_id": role,
                "sample_ids": [role + "-1", role + "-2"], "sample_namespace": "synthetic",
                "features": [{"name": "input_x", "unit": "1"}], "coordinate_frame": "synthetic-scalar",
                "time_origin": "2026-10-01T00:00:00Z", "time_unit": "s"}).to_dict()
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        response = client.get("/online-drift/contracts")
        response.raise_for_status()
        save("contracts.json", response.json())
        for name, threshold, minimum, expected in (
            ("exceeded", .5, 2, "threshold_exceeded"),
            ("boundary", 1., 2, "within_thresholds"),
            ("insufficient", .5, 3, "insufficient_samples"),
        ):
            request = dict(references, thresholds=[threshold], minimum_samples=minimum)
            save(name + "_request.json", request)
            response = client.post("/online-drift/evaluate", json=request)
            response.raise_for_status()
            report = response.json()["report"]
            if report["status"] != expected or report["execution_authorized"] or report["model_binding_verified"]:
                raise RuntimeError("drift example evidence mismatch")
            if (minimum <= 2 and report["metrics"]["maximum_distance"] != 1.) or (minimum > 2 and report["metrics"] is not None):
                raise RuntimeError("drift example metric mismatch")
            save(name + "_report.json", report)
        if client.get("/jobs").json()["jobs"]:
            raise RuntimeError("read-only example created jobs")
    save("verification.json", {"synthetic_data": True, "created_jobs": 0,
        "training_performed": False, "model_execution": False, "three_statuses_http_checked": True,
        "business_threshold_calibrated": False})
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    print(run(parser.parse_args().output_dir))
