"""Custom fixed architectures with scalar TPE search, real CPU HTTP delivery."""

import json
import os

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_geometry import layout
from dsnnml.service.app import create_app
from scripts.generate_cnn_nd_samples import SHAPES, arrays, parameters
from tests.service.test_tpe_admission import prepared


@pytest.mark.skipif(os.name != "nt", reason="Owned Windows TPE CPU execution")
@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("startup,trials", [(1, 2), (2, 2), (2, 3)], ids=["exhausted", "startup", "adaptive"])
def test_real_custom_nd_tpe_http_delivery(tmp_path, dimension, startup, trials):
    order, _, _ = prepared(tmp_path)
    params = parameters(dimension)
    hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo.update(timeout_seconds=300, search_space={"lr": [.001, .002]}, max_trials=2, startup_trials=startup)
    if trials == 3:
        hpo.update(search_space={"lr": [.0001 * i for i in range(1, 17)]}, max_trials=3, max_suggestions=64)
    params.update(epochs=1, hpo=hpo)
    order["recipe_snapshot"]["nodes"][0]["parameters"] = params
    values = arrays(dimension)
    path = tmp_path / "nd.npz"
    np.savez_compressed(path, **values)
    order["data_bindings"]["cnn.training_data"] = ArtifactRef.from_local_file(
        "nd", path, kind="dataset", format="npz", metadata={"contract_id": "grid-supervised-v1",
        "input_variables": params["input_variables"], "output_variables": params["output_variables"]}).to_dict()
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        preview = client.post("/cnn/tpe/preflight/data", json={"order": order})
        assert preview.status_code == 200, preview.text
        assert preview.json()["spatial_shape"] == list(SHAPES[dimension])
        submitted = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "nd"})
        assert submitted.status_code == 202, submitted.text
        run_id = submitted.json()["job_id"]
        manager = app.state.manager
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=180)
        state = client.get("/jobs/" + run_id).json()
        if startup == 1:
            assert state["status"] == "failed"
            assert "suggestion budget exhausted" in state["error"]
            journal_files = sorted((manager.jobs_dir / run_id / "tpe" / "journal").glob("*.json"))
            journal = json.loads(journal_files[-1].read_text())
            assert [item["kind"] for item in journal["history"]] == ["completed"] + ["duplicate"] * 7
            assert len(journal["receipts"]) == 1
            assert client.get("/jobs/" + run_id + "/model").status_code == 409
            assert not manager._futures
            return
        assert state["status"] == "succeeded", state
        journal_files = sorted((manager.jobs_dir / run_id / "tpe" / "journal").glob("*.json"))
        journal = json.loads(journal_files[-1].read_text())
        completed = [item for item in journal["history"] if item["kind"] == "completed"]
        assert len(completed) == len(journal["receipts"]) == trials
        assert len({item["params"]["lr"] for item in completed}) == trials
        if trials == 3:
            assert len(completed) > journal["spec"]["startup_trials"]
            assert completed[-1]["number"] >= journal["spec"]["startup_trials"]
        response = client.get("/jobs/" + run_id + "/card")
        assert response.status_code == 200, response.text
        extra = response.json()["extra"]
        assert extra["component_definition"] == params["component_definition"]
        assert extra["flatten_order"] == layout(dimension)
        assert extra["input_shape"] == [None, 2, *SHAPES[dimension]]
        model = client.get("/jobs/" + run_id + "/model")
        assert model.status_code == 200
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        for count in (1, 3):
            batch = values["test_grids"][:count].reshape(count, -1)
            outputs = session.run(None, {"grids": batch})[0]
            assert outputs.shape == (count, 2) and np.isfinite(outputs).all()
        assert len(manager._orders.list_runs()) == 1 and not manager._futures
