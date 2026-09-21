import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _dataset, _request, _wait


@pytest.mark.parametrize("field", ["epochs", "batch_size", "seed"])
def test_candidate_rejects_boolean_training_numbers(tmp_path, field):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/jobs/missing/candidates", json={"artifact": {}, "reason": "test", field: True})
        assert response.status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("parent_policy", ["runtime_policy", "fresh"])
def test_candidate_inherits_weights_and_preserves_parent(tmp_path, parent_policy):
    parent_data = tmp_path / "parent.npz"
    _dataset(parent_data)
    with np.load(parent_data) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["train_targets"] = arrays["train_targets"] + .1
    np.savez(tmp_path / "new.npz", **arrays)
    artifact = ArtifactRef.from_local_file("new-data", tmp_path / "new.npz", kind="dataset", format="npz")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json={**_request(parent_data), "initialization_policy": parent_policy})
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        checkpoint = jobs / parent / "cnn/cnn_field.pt"
        before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        parent_card = client.get(f"/jobs/{parent}/card").json()
        count_before = len(client.get("/jobs").json()["jobs"])
        preview = client.post(f"/jobs/{parent}/candidates/validate", json={
            "artifact": artifact.to_dict(), "reason": "synthetic drift", "epochs": 2, "batch_size": 4,
        })
        assert preview.status_code == 200, preview.text
        assert preview.json()["eligible"] is True, preview.text
        assert len(client.get("/jobs").json()["jobs"]) == count_before
        response = client.post(f"/jobs/{parent}/candidates", json={"artifact": artifact.to_dict(), "reason": "synthetic drift", "epochs": 2, "batch_size": 4})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        assert child != parent
        status = _wait(client, child)
        assert status["status"] == "succeeded", status
        lineage = status["summary"]["incremental"]
        assert lineage["parent_job_id"] == parent and lineage["auto_publish"] is False
        assert lineage["checkpoint_sha256"] == before
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before
        card = client.get(f"/jobs/{child}/card").json()
        assert card["normalization"] == parent_card["normalization"]
        assert client.get(f"/jobs/{parent}/card").json() == parent_card
        assert client.get(f"/jobs/{child}/model").status_code == 200
        retrain = client.post(f"/jobs/{child}/retrain", json={"idempotency_key": "candidate-retrain"})
        assert retrain.status_code == 202, retrain.text
        retrained = retrain.json()["job_id"]
        retrained_status = _wait(client, retrained)
        assert retrained_status["status"] == "succeeded", retrained_status.get("error")
        assert retrained_status["summary"]["resumed_from_epoch"] == 0
        provenance = retrained_status["summary"]["configuration_source"]
        assert provenance["job_id"] == child and provenance["removed_parent_settings"]
        assert client.get(f"/jobs/{child}/card").json() == card
        assert client.get(f"/jobs/{parent}/card").json() == parent_card
