import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import candidate_parent_report


def parent_files(tmp_path):
    root = tmp_path / "parent-run"
    (root / "cnn").mkdir(parents=True)
    (root / "onnx").mkdir()
    order = {"recipe_snapshot": {"nodes": [
        {"component": "CNNFieldEncoder", "parameters": {}},
    ]}}
    (root / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (root / "cnn/cnn_field.pt").write_bytes(b"not-deserialized-by-this-preflight")
    (root / "onnx/blackbox_step.onnx").write_bytes(b"not-inference-validated")
    return {"job_id": root.name, "status": "succeeded"}, root / "order.json", root / "onnx/blackbox_step.onnx"


def test_prerequisites_do_not_claim_tensor_or_dataset_eligibility(tmp_path):
    parent, order, model = parent_files(tmp_path)
    before = {p: p.read_bytes() for p in order.parent.rglob("*") if p.is_file()}
    result = candidate_parent_report(parent, order, model)
    assert result["eligible"] is True
    assert result["parent_eligibility"] == "not_fully_evaluated"
    assert result["check_scope"] == "submission_prerequisites"
    assert "snapshot_tensor_state" in result["pending_checks"]
    assert "new_dataset_compatibility" in result["pending_checks"]
    assert result["observed_hashes"]["model_sha256"] == hashlib.sha256(model.read_bytes()).hexdigest()
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("status", ["failed", "canceled", "pending", "running"])
def test_only_successful_parents_pass(tmp_path, status):
    parent, order, model = parent_files(tmp_path)
    result = candidate_parent_report({**parent, "status": status}, order, model)
    assert result["eligible"] is False
    assert result["issues"][0]["code"] == "PARENT_NOT_SUCCEEDED"
    assert result["observed_hashes"] == {}


@pytest.mark.parametrize("mutation,code", [
    ("hpo", "CANDIDATE_PARENT_UNSUPPORTED"),
    ("non_cnn", "CANDIDATE_PARENT_UNSUPPORTED"),
    ("bad_json", "PARENT_ARTIFACT_INVALID"),
    ("missing_model", "PARENT_ARTIFACT_MISSING"),
    ("empty_model", "PARENT_ARTIFACT_INVALID"),
    ("oversized_model", "PARENT_ARTIFACT_INVALID"),
    ("missing_order", "CANDIDATE_PARENT_UNSUPPORTED"),
])
def test_invalid_parent_is_consistent_between_preview_and_admission(tmp_path, monkeypatch, mutation, code):
    parent, order, model = parent_files(tmp_path)
    if mutation in ("hpo", "non_cnn"):
        payload = json.loads(order.read_text(encoding="utf-8"))
        node = payload["recipe_snapshot"]["nodes"][0]
        if mutation == "hpo":
            node["parameters"]["hpo"] = {}
        else:
            node["component"] = "GNNTopologyModel"
        order.write_text(json.dumps(payload), encoding="utf-8")
    elif mutation == "bad_json":
        order.write_text("{private-path-invalid", encoding="utf-8")
    elif mutation == "missing_model":
        model.unlink()
    elif mutation == "missing_order":
        order.unlink()
    elif mutation == "empty_model":
        model.write_bytes(b"")
    else:
        with model.open("wb") as stream:
            stream.seek(128 * 1024 * 1024)
            stream.write(b"x")
    app = create_app(jobs_dir=tmp_path, runner=lambda ctx: {})
    monkeypatch.setattr(app.state.manager, "get", lambda job_id: parent if job_id == parent["job_id"] else None)
    with TestClient(app) as client:
        response = client.get(f"/jobs/{parent['job_id']}/candidate-parent-validation")
        assert response.status_code == 200
        assert response.json()["eligible"] is False
        assert response.json()["issues"][0]["code"] == code
        assert "private-path-invalid" not in response.text
        response = client.post(f"/jobs/{parent['job_id']}/candidates", json={"artifact": {}, "reason": "test"})
        assert response.status_code in (409, 422)
        assert response.json()["error"]["code"] == code
        assert client.get("/jobs").json()["jobs"] == []


def test_unknown_parent_is_404(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path)) as client:
        response = client.get("/jobs/missing/candidate-parent-validation")
        assert response.status_code == 404
        assert response.json()["error"]["code"] == "JOB_NOT_FOUND"


def test_observed_hash_is_not_a_reusable_permission(tmp_path):
    parent, order, model = parent_files(tmp_path)
    first = candidate_parent_report(parent, order, model)
    model.write_bytes(b"changed")
    second = candidate_parent_report(parent, order, model)
    assert first["observed_hashes"] != second["observed_hashes"]
    model.unlink()
    assert candidate_parent_report(parent, order, model)["eligible"] is False
