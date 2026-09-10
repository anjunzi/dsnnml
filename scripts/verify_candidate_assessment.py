# ruff: noqa: E402, I001
"""Owned real-HTTP CNN paired assessment smoke; synthetic evidence, not approval."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort

from scripts._smoke_http import smoke_client
from scripts.generate_minimal_cnn_dataset import generate
from scripts.verify_installed_evolution import wait


def run(root, device):
    bodies = {}
    for offset, role in enumerate(("parent", "candidate", "retention_data", "adaptation_data")):
        generated = generate(root / role, seed=42 + offset)
        body = json.loads(generated["request"].read_text(encoding="utf-8"))
        body.pop("idempotency_key", None)
        body["device"] = device
        ref = next(iter(body["data_bindings"].values()))
        parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
        ref["artifact_id"] = role + "-synthetic-v1"
        ref["metadata"].update(dataset_version=role + "-seed-" + str(42 + offset),
                               input_variables=parameters["input_variables"],
                               output_variables=parameters["output_variables"])
        bodies[role] = body
    assessment = {role: next(iter(bodies[role]["data_bindings"].values()))
                  for role in ("retention_data", "adaptation_data")}
    with smoke_client(root / "jobs", 180, "http") as (client, transport):
        response = client.post("/production-orders", json=bodies["parent"])
        response.raise_for_status()
        parent = response.json()["job_id"]
        wait(client, parent)
        response = client.get("/jobs/" + parent + "/model")
        response.raise_for_status()
        parent_model = response.content
        request = {"artifact": next(iter(bodies["candidate"]["data_bindings"].values())),
                   "reason": "independently seeded synthetic HTTP assessment", "epochs": 1,
                   "assessment": assessment}
        response = client.post("/jobs/" + parent + "/candidates", json=request)
        response.raise_for_status()
        child = response.json()["job_id"]
        status = wait(client, child)
        report = status["summary"]["candidate_assessment"]
        response = client.get("/jobs/" + child + "/model")
        response.raise_for_status()
        child_model = response.content
        assert client.get("/jobs/" + parent + "/model").content == parent_model
        assert report["status"] == "review_required" and not report["auto_publish"]
        assert not report["production_approved"] and not report["used_for_training_or_selection"]
        for label, model in (("parent", parent_model), ("candidate", child_model)):
            assert report["model_sha256"][label] == hashlib.sha256(model).hexdigest()
            session = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
            for role in assessment:
                with np.load(root / role / "cnn_grids_minimal.npz", allow_pickle=False) as data:
                    grids = data["test_grids"]
                    prediction = session.run(None, {session.get_inputs()[0].name: grids.reshape(len(grids), -1)})[0]
                    rmse = np.sqrt(np.mean((prediction.astype(np.float64) - data["test_targets"]) ** 2, axis=0))
                names = assessment[role]["metadata"]["output_variables"]
                for index, name in enumerate(names):
                    np.testing.assert_allclose(report["datasets"][role][label + "_metrics"][name]["rmse"], rmse[index], rtol=1e-6)
        return {"status": "succeeded", "device": device, "transport": transport,
                "synthetic": True, "production_approved": False,
                "independent_rmse_verified": True, "parent_unchanged": True, "assessment": report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda:0"))
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dsnnml-assessment-") as temporary:
        report = run(Path(temporary), args.device)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "assessment"}))


if __name__ == "__main__":
    main()
