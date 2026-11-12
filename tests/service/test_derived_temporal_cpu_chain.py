"""Authorized minimum same-grid derived CPU lifecycle."""
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service import test_temporal_candidate_api as candidates
from tests.service import test_temporal_field_api as ordinary
from tests.service.test_temporal_design_plan import recipe


def assert_definitions(root):
    count = 0
    for path in root.rglob("*.pt"):
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and payload.get("schema") == "same-grid-temporal-final-v2":
            assert set(payload["component_definitions"]) == {"PODReducer", "LSTMBlackbox"}
            assert payload["component_definitions"]["LSTMBlackbox"]["architecture"]["hidden_dims"] == payload["hidden_dims"]
            count += 1
    assert count


def test_new_training_and_independent_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ordinary, "recipe", recipe)
    ordinary.test_api_two_runs_have_independent_artifacts(tmp_path)
    assert_definitions(tmp_path)


def test_completed_stage_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(ordinary, "recipe", recipe)
    ordinary.test_failed_decoder_retry_reuses_completed_stages(tmp_path, monkeypatch)
    assert_definitions(tmp_path)


def test_candidate_delivery(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "recipe", recipe)
    candidates.test_public_process_candidate_preview_delivery_and_owned_cleanup(tmp_path, "cpu")
    assert_definitions(tmp_path)


def test_candidate_epoch_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "recipe", recipe)
    candidates.test_native_failure_resume_and_other_candidate_isolation(tmp_path, monkeypatch)
    assert_definitions(tmp_path)


def test_candidate_assessment_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "recipe", recipe)
    candidates.test_assessment_failure_retry_of_retry_reuses_owned_stages(tmp_path, monkeypatch)
    assert_definitions(tmp_path)


def test_automatic_rank_and_retrain(tmp_path, monkeypatch):
    monkeypatch.setattr(candidates, "recipe", lambda: recipe(None))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=candidates.inline_runner())) as client:
        parent = candidates.parent_job(client, tmp_path)
        result = client.post(f"/jobs/{parent}/retrain", json={})
        assert result.status_code == 202, result.text
        info = ordinary.wait(client, result.json()["job_id"])
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["configuration_source"]["kind"] == "configuration_only"
    assert_definitions(tmp_path)


@pytest.mark.parametrize("problem", ["gpu", "duplicate", "digest", "decoder", "hpo", "missing"])
def test_reject_before_run(tmp_path, problem):
    graph = recipe()
    if problem == "duplicate":
        graph["nodes"][1]["parameters"]["hidden_dims"] = [4]
    elif problem == "digest":
        graph["nodes"][0]["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
    elif problem == "decoder":
        graph["nodes"][2]["parameters"] = {"basis": "other.pt"}
    elif problem == "hpo":
        graph["nodes"][1]["parameters"]["hpo"] = {}
    elif problem == "missing":
        graph["nodes"][0]["parameters"] = {"n_modes": 2}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json={"name": "invalid", "recipe_snapshot": graph,
            "data_bindings": {"pod.snapshots": candidates.artifact(tmp_path, "data", 0.)},
            "device": "cuda:0" if problem == "gpu" else "cpu", "requested_delivery_format": "onnx"})
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
