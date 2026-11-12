"""Minimal real HTTP order through the default isolated CPU executor."""

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_modal_production import graph
from tests.service.test_cnn_api import _wait
from tests.service.test_modal_dataset import artifact


def test_modal_http_order_and_delivery(tmp_path):
    recipe = graph()
    recipe["nodes"][0]["parameters"].update(hidden=4, epochs=2, batch_size=2)
    ref = artifact(tmp_path)
    request = {
        "order_id": "modal-order", "name": "modal coefficient compensation", "device": "cpu",
        "requested_delivery_format": "onnx", "idempotency_key": "modal-once",
        "recipe_snapshot": recipe, "data_bindings": {"modal.training_data": ref},
        "acceptance_criteria": [{"criterion_id": "modal-test-only", "metric": "modal_recovered_energy_fraction",
                                 "operator": "gte", "threshold": -1e6, "scope": "end_to_end",
                                 "unit": "1", "required": True}],
    }
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        declaration = client.post("/model-graphs/validate", json={"graph": recipe})
        assert declaration.status_code == 200, declaration.text
        capabilities = declaration.json()["training_capabilities"]
        modes = {item["operation"]: item for item in capabilities["modes"]}
        assert modes["fine_tune"]["status"] == "unsupported"
        assert modes["fine_tune"]["endpoint"] is None
        assert modes["new_training"]["initialization_policies"] == ["runtime_policy", "fresh"]
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        identifier = response.json()["job_id"]
        result = _wait(client, identifier)
        assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + identifier + "/card").json()
        assert card["evaluation"]["sample_count"] == 2
        assert not card["evaluation"]["physical_stability_verified"]
        assert card["input_variables"] == ["mode_0"]
        assert card["output_variables"] == ["mode_1", "mode_2"]
        assert result["acceptance_status"] == "passed"
        assert card["acceptance"]["publishable"] is True
        assert card["acceptance"]["criteria"][0]["actual"] == card["evaluation"]["recovered_energy_fraction"]
        assert client.get("/jobs/" + identifier + "/model").status_code == 200
        assert "node_process" in client.get("/jobs/" + identifier + "/stages").text
        replay = client.post("/production-orders", json=request)
        assert replay.status_code == 202, replay.text
        assert replay.json()["job_id"] == identifier
        source_model = client.get("/jobs/" + identifier + "/model").content
        source_card = client.get("/jobs/" + identifier + "/card").json()
        impossible = {**request["acceptance_criteria"][0], "threshold": 2}
        retrain = client.post(f"/jobs/{identifier}/retrain", json={
            "idempotency_key": "modal-fresh", "acceptance_criteria": [impossible]})
        assert retrain.status_code == 202, retrain.text
        fresh_id = retrain.json()["job_id"]
        assert fresh_id != identifier
        fresh = _wait(client, fresh_id)
        assert fresh["status"] == "succeeded", fresh
        assert fresh["source_job_id"] == "" and fresh["attempt"] == 1
        fresh_card = client.get(f"/jobs/{fresh_id}/card").json()
        assert fresh_card["training"]["resumed_from_epoch"] == 0
        assert fresh["acceptance_status"] == "failed"
        assert fresh_card["acceptance"]["publishable"] is False
        assert fresh_card["acceptance"]["criteria"][0]["actual"] == fresh_card["evaluation"]["recovered_energy_fraction"]
        assert client.get(f"/jobs/{fresh_id}/model").status_code == 200
        assert client.get(f"/jobs/{identifier}/model").content == source_model
        assert client.get(f"/jobs/{identifier}/card").json() == source_card
    # App shutdown waits for the worker's post-success maintenance to finish.
    progress = tmp_path / "jobs" / identifier / "modal/in_progress"
    assert progress.is_dir()
    assert not list(progress.glob("*-resume.json"))
    assert not list(progress.glob("*.pt"))
    assert (tmp_path / "jobs" / identifier / "modal/modal.pt").is_file()
