"""Ordinary LSTM CPU batch recovery through real service lifecycle."""

import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_pinn_candidate_api import request as physics_request
from tests.service.test_lstm_snapshot_api import _request


@pytest.mark.parametrize("fault", ["zero_weight", "diagnostic_only", "wrong_target", "duplicate"])
def test_batch_does_not_bypass_fixed_physics_contract(tmp_path, fault):
    request = physics_request(tmp_path)
    graph = request["recipe_snapshot"]
    network = next(node for node in graph["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"]["checkpoint_interval_batches"] = 1
    physics = next(node for node in graph["nodes"] if node["component"] == "PINNConstraint")
    if fault == "zero_weight":
        physics["parameters"]["lambda_pde"] = 0
    elif fault == "diagnostic_only":
        physics["parameters"]["equations"] = ["mass_conservation"]
    elif fault == "wrong_target":
        physics["parameters"]["target_node"] = "missing"
    else:
        graph["nodes"].append(dict(physics, node_id="duplicate-physics"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        result = client.post("/production-orders", json=request)
        assert result.status_code == 422, result.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("value", [-1, True, "1", 1.5])
def test_invalid_interval_never_creates_run(tmp_path, value):
    request = _request(tmp_path)
    request["device"] = "cpu"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = value
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("device", ["auto", "cuda:0"])
def test_batch_requires_explicit_cpu_before_discovery(tmp_path, device):
    from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device

    request = _request(tmp_path)
    graph = request["recipe_snapshot"]
    graph["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
    with pytest.raises(ComputeDeviceError, match="CPU"):
        ensure_candidate_device(graph, device)


@pytest.mark.parametrize("family", ["preset", "designed", "physics"])
@pytest.mark.parametrize("failure", ["batch", "export"])
def test_batch_and_delivery_failure_restore_after_service_reopen(tmp_path, family, failure):
    request = {"preset": _request, "designed": designed_request, "physics": physics_request}[family](tmp_path)
    request["device"] = "cpu"
    network = next(node for node in request["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"]["checkpoint_interval_batches"] = 1
    jobs = tmp_path / "jobs"
    from tests.service.ordinary_failure_boundary import runner

    app = create_app(jobs_dir=jobs, runner=runner(failure))
    with TestClient(app) as client:
        graph = client.post("/model-graphs/validate", json={"graph": request["recipe_snapshot"]}).json()
        assert graph["production_ready"], graph
        recovery = next(node for node in graph["training_capabilities"]["recovery"]["nodes"]
                        if node["component"] == "LSTMBlackbox")
        assert recovery["granularities"] == ["completed_batch"]
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        result = _wait(client, source)
        app.state.manager.shutdown(wait=True)
        assert result["status"] == "failed", result
        assert "outage" in result["error"], result["error"]
        root = jobs / source / "checkpoints" / "in_progress"
        manifest = json.loads(next(root.glob("*-resume.json")).read_text(encoding="utf-8"))
        assert manifest["completed_epoch"] == (0 if failure == "batch" else 2)
        assert manifest["completed_batches"] == (1 if failure == "batch" else 0)
        before = {p: p.read_bytes() for p in root.iterdir()}

    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        app.state.manager.shutdown(wait=True)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_batch"] == manifest["completed_batches"]
        assert result["summary"]["resumed_from_epoch"] == manifest["completed_epoch"]
        assert result["summary"]["resume_source_job_id"] == source
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert client.get(f"/jobs/{target}/card").json()["training"]["resume_granularity"] == "completed_batch"
        assert not list((jobs / target / "checkpoints" / "in_progress").glob("*-resume.json"))
        assert before == {p: p.read_bytes() for p in root.iterdir()}
        if failure == "export":
            assert not [e for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
