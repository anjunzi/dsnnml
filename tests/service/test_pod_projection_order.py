"""Minimal CPU production order through the default node-process runner."""

import copy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_projection_build import sources
from tests.service.test_pod_projection_execution import inputs


def order(tmp_path):
    source, basis = sources(tmp_path)
    _, trajectory = inputs(tmp_path)
    return {"order_id": "pod-projection-order", "name": "POD projection CPU",
            "device": "cpu", "requested_delivery_format": "bundle", "idempotency_key": "once",
            "recipe_snapshot": {"graph_id": "pod-projection-v1", "name": "POD projection",
                "training_mode": "staged", "edges": [], "output_node": "pod",
                "nodes": [{"node_id": "pod", "component": "PODProjection", "kind": "reduction", "trainable": False,
                           "input_ports": ["source", "basis", "trajectory"], "output_ports": ["projection"],
                           "parameters": {"sample_period_seconds": .25}}]},
            "data_bindings": {"pod.source": source, "pod.basis": basis, "pod.trajectory": trajectory}}


def test_real_order_default_process_delivery_and_replay(tmp_path):
    body = order(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        accepted = client.post("/production-orders", json=body)
        assert accepted.status_code == 202, accepted.text
        job_id = accepted.json()["job_id"]
        result = _wait(client, job_id)
        assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + job_id + "/card").json()
        assert card["training"]["training_performed"] is False
        assert card["evaluation"]["per_variable"]["states/temperature_1"]["rmse"] > 1
        bundle = client.get("/jobs/" + job_id + "/bundle")
        assert bundle.status_code == 200
        assert bundle.headers["content-type"] == "application/zip"
        assert bundle.content.startswith(b"PK")
        assert "node_process" in str(result) or "node_process" in client.get("/jobs/" + job_id + "/stages").text
        assert client.post("/production-orders", json=body).json()["job_id"] == job_id


@pytest.mark.parametrize("fault", ["gpu", "trainable", "missing_binding", "units", "fresh", "extra_parameter", "onnx"])
def test_invalid_order_rejected_before_job(tmp_path, fault):
    body = copy.deepcopy(order(tmp_path))
    node = body["recipe_snapshot"]["nodes"][0]
    if fault == "gpu":
        body["device"] = "cuda"
    elif fault == "trainable":
        node["trainable"] = True
    elif fault == "missing_binding":
        del body["data_bindings"]["pod.source"]
    elif fault == "units":
        body["data_bindings"]["pod.basis"]["metadata"]["states"][0]["unit"] = "C"
    elif fault == "fresh":
        body["initialization_policy"] = "fresh"
    elif fault == "onnx":
        body["requested_delivery_format"] = "onnx"
    else:
        node["parameters"]["epochs"] = 1
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("corrupt", [None, "source", "basis", "trajectory", "bundle"])
def test_retry_after_delivery_failure_revalidates_sources(tmp_path, monkeypatch, corrupt):
    body = order(tmp_path)
    jobs = tmp_path / "jobs"

    def fail_delivery(*args, **kwargs):
        raise RuntimeError("injected after POD node publication")

    with monkeypatch.context() as patch:
        patch.setattr("dsnnml.service.run_delivery.finalize_run_delivery", fail_delivery)
        with TestClient(create_app(jobs_dir=jobs)) as client:
            submitted = client.post("/production-orders", json=body)
            assert submitted.status_code == 202, submitted.text
            original = submitted.json()["job_id"]
            assert _wait(client, original)["status"] == "failed"
    stage_path = next((jobs / original / "stages").glob("*.json"))
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    assert stage["status"] == "succeeded"
    original_files = {name: Path(path).read_bytes() for name, path in stage["artifacts"].items()}
    if corrupt == "bundle":
        Path(stage["artifacts"]["bundle"]).write_bytes(b"damaged completed stage")
    elif corrupt:
        from dsnnml.domain.artifacts import ArtifactRef

        ArtifactRef.from_value(body["data_bindings"]["pod." + corrupt]).local_path().write_bytes(b"damaged input")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/jobs/" + original + "/retry", json={"idempotency_key": "retry-once"})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        result = _wait(client, retry)
        if corrupt in {"source", "basis", "trajectory"}:
            assert result["status"] == "failed", result
            assert client.get("/jobs/" + retry + "/bundle").status_code != 200
            return
        assert result["status"] == "succeeded", result
        restored_path = next((jobs / retry / "stages").glob("*.json"))
        restored = json.loads(restored_path.read_text(encoding="utf-8"))
        if corrupt is None:
            assert restored["cache_origin"]["source_job_id"] == original
            assert restored["cache_origin"]["type"] == "source_job"
            copied_card = json.loads(Path(restored["artifacts"]["card"]).read_text(encoding="utf-8"))
            assert copied_card["job_id"] == retry
            assert copied_card["artifacts"]["report"] == restored["artifacts"]["report"]
        else:
            assert not restored.get("cache_origin")
        assert client.get("/jobs/" + retry + "/bundle").content == original_files["bundle"]
        for name, path in stage["artifacts"].items():
            if name != corrupt:
                assert Path(path).read_bytes() == original_files[name]
        replay = client.post("/jobs/" + original + "/retry", json={"idempotency_key": "retry-once"})
        assert replay.json()["job_id"] == retry
