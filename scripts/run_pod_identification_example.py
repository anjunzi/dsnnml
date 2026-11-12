"""Minimal sampled identification through real HTTP handlers and CPU subprocess.

python -m scripts.run_pod_identification_example --output-dir NEW_DIRECTORY
No listening socket, GPU, deployment or overwrite; existing dependencies only.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- Windows native DLL ordering
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction.pod_identification_artifact import load_identification_artifact
from dsnnml.service.app import create_app


def run(output):
    root = Path(output).absolute()
    root.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (root / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")

    def trajectory(initial, controls):
        z, outputs = [initial], []
        for control in controls:
            outputs.append([2 * z[-1] + .4 * control + 7])
            z.append(.8 * z[-1] + .5 * control + .2)
        return {"states": np.column_stack((np.array(z) + 3, np.full(len(z), -2.))),
                "controls": np.array(controls).reshape(-1, 1), "outputs": np.array(outputs),
                "times_seconds": np.arange(len(z)) * .25}

    train = trajectory(1, [0., 2., -1.])
    test = trajectory(8, [-3., .2, 4.])
    # Fit the basis exclusively from training states, never from held-out data.
    mean = train["states"].mean(axis=0)
    _, _, vh = np.linalg.svd(train["states"] - mean, full_matrices=False)
    np.savez(root / "basis.npz", basis=vh[:1].T, mean=mean)
    np.savez(root / "training.npz", **train)
    np.savez(root / "evaluation.npz", **test)
    states = [{"name": "x0", "unit": "1"}, {"name": "x1", "unit": "1"}]
    axes = {"coordinate_frame": "synthetic-2", "states": states}

    def ref(name, metadata):
        return ArtifactRef.from_local_file(name, root / (name + ".npz"), kind="dataset", format="npz",
                                            version="synthetic-1", metadata=metadata).to_dict()

    request = {"basis": ref("basis", {"contract_id": "pod-identification-basis-v1", **axes,
                                       "fit_group_ids": ["train-experiment"]}), "sample_period_seconds": .25}
    for role, group in (("training", "train-experiment"), ("evaluation", "test-experiment")):
        request[role] = [ref(role, {"contract_id": "pod-identification-trajectory-v1", **axes,
            "controls": [{"name": "u", "unit": "1"}], "outputs": [{"name": "y", "unit": "1"}],
            "group_id": group, "role": role, "time_unit": "s", "control_hold": "zero_order",
            "output_alignment": "interval_start"})]
    save("build_request.json", request)
    with TestClient(create_app(jobs_dir=root / "jobs")) as client:
        catalog = client.get("/pod-identifications/contracts")
        catalog.raise_for_status()
        save("contracts.json", catalog.json())
        created = client.post("/pod-identifications", json=request)
        created.raise_for_status()
        registered = created.json()
        save("registration.json", registered)
        identifier = registered["artifact"]["artifact_id"]
        queried = client.get("/pod-identifications/" + identifier)
        queried.raise_for_status()
        assert queried.json() == registered
        downloaded = client.get("/pod-identifications/" + identifier + "/model")
        downloaded.raise_for_status()
        raw = downloaded.content
        assert "sha256:" + hashlib.sha256(raw).hexdigest() == registered["artifact"]["checksum"]
        (root / "identification.zip").write_bytes(raw)
        assert client.get("/jobs").json()["jobs"] == []
        recipe = json.loads((Path(__file__).resolve().parents[1] / "contracts/examples/pod-identification-recipe.json").read_text(encoding="utf-8"))
        order = {"order_id": "pod-identification-example", "name": "辨识生产示例", "device": "cpu",
            "requested_delivery_format": "bundle", "idempotency_key": "example", "recipe_snapshot": recipe,
            "data_bindings": {"identify.basis": request["basis"], "identify.training_0": request["training"][0],
                              "identify.evaluation_0": request["evaluation"][0]},
            "acceptance_criteria": [{"criterion_id": "output", "metric": "max_output_relative_l2", "operator": "lte",
                                     "threshold": 1e-10, "scope": "end_to_end", "unit": "1", "required": True}]}
        save("production_order.json", order)
        response = client.post("/production-orders", json=order)
        response.raise_for_status()
        job_id = response.json()["job_id"]
        for _ in range(200):
            result = client.get("/jobs/" + job_id).json()
            if result["status"] in {"succeeded", "failed", "canceled"}:
                break
            time.sleep(.1)
        assert result["status"] == "succeeded", result
        save("production_run.json", result)
        delivered = client.get("/jobs/" + job_id + "/bundle")
        delivered.raise_for_status()
    model, _ = load_identification_artifact(raw, expected_sha256=registered["artifact"]["checksum"][7:])
    predicted = model.rollout(test["states"][0], test["controls"], times_seconds=test["times_seconds"])
    np.testing.assert_allclose(predicted["outputs"], test["outputs"], atol=1e-10, rtol=0)
    save("verification.json", {"synthetic_only": True, "training_transitions": 3, "evaluation_transitions": 3,
                               "downloaded_model_prediction_checked": True, "production_order_supported": True})
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True)
    print(run(parser.parse_args().output_dir))
