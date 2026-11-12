"""Opt-in public architecture preflight, delivery and failure recovery."""

import json
import os

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_root_dispatch
from dsnnml.service.app import create_app
from scripts.generate_cnn_nd_samples import arrays
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_architecture_execution import compiled_architecture
from tests.service.test_tpe_supervision import _partial_tpe_failure


@pytest.mark.skipif(os.name != "nt", reason="Real owned architecture HTTP CPU delivery")
@pytest.mark.parametrize("dimension,recover", [(1, False), (2, False), (3, False), (2, True)])
def test_real_architecture_http_preflight_delivery_and_retry(tmp_path, monkeypatch, dimension, recover):
    order = compiled_architecture(tmp_path, dimension)["order"]
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params["epochs"] = 2 if recover else 1
    params["hpo"]["timeout_seconds"] = 300
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        for endpoint in ("configuration", "data"):
            preview = client.post("/cnn/tpe/preflight/" + endpoint, json={"order": order})
            assert preview.status_code == 200, preview.text
            assert not preview.json()["dispatch_authorized"]
        assert not manager._orders.list_runs()
        caps = client.get("/capabilities/cnn-tpe").json()
        definition = caps["parameter_schema"]["properties"]["search_space"]["properties"]["component_definition"]
        assert definition["description_zh"] and definition["items"]["type"] == "object"

        def finish(response):
            assert response.status_code == 202, response.text
            run_id = response.json()["job_id"]
            with manager._lock:
                future = manager._futures[run_id]
            future.result(timeout=600)
            return run_id, client.get("/jobs/" + run_id).json()

        body = {**order, "idempotency_key": "architecture"}
        with monkeypatch.context() as fault:
            if recover:
                fault.setattr(tpe_root_dispatch, "_search_worker", _partial_tpe_failure)
            run_id, state = finish(client.post("/cnn/tpe/orders", json=body))
        source, files, source_id = None, None, run_id
        if recover:
            assert state["status"] == "failed" and "owned partial TPE failure" in state["error"]
            source = manager._orders.get_run_with_order(source_id)
            files = _files(manager.jobs_dir / source_id)
            url = "/cnn/tpe/jobs/" + source_id + "/retry"
            body = {"idempotency_key": "resume", "reason": "architecture HTTP"}
            run_id, state = finish(client.post(url, json=body))
        else:
            url = "/cnn/tpe/orders"
        assert state["status"] == "succeeded", state
        journal = json.loads(sorted((manager.jobs_dir / run_id / "tpe/journal").glob("*.json"))[-1].read_text())
        assert len(journal["receipts"]) == 2
        selected = min(journal["receipts"], key=lambda r: (r["record"]["best_val_loss"], r["record"]["trial"]))
        card = client.get("/jobs/" + run_id + "/card")
        assert card.status_code == 200
        assert card.json()["extra"]["component_definition"] == selected["record"]["parameters"]["component_definition"]
        model = client.get("/jobs/" + run_id + "/model")
        assert model.status_code == 200
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        output = session.run(None, {"grids": arrays(dimension)["test_grids"].reshape(5, -1)})[0]
        assert output.shape == (5, 2) and np.isfinite(output).all()
        repeated = client.post(url, json=body)
        assert repeated.status_code == 202 and repeated.json()["idempotent_replay"]
        assert repeated.json()["job_id"] == run_id
        if recover:
            assert manager._orders.get_run_with_order(source_id) == source
            assert _files(manager.jobs_dir / source_id) == files
        assert len(manager._orders.list_runs()) == (2 if recover else 1)
        assert not manager._futures and not manager._cancel_tokens


@pytest.mark.parametrize("fault", ["disabled", "mixed_kernel", "digest", "missing_base"])
def test_architecture_http_refuses_before_registration(tmp_path, monkeypatch, fault):
    # Invalid architecture must be rejected even when runtime requirements pass.
    # Actual owned-runtime validation belongs to the real delivery tests above.
    monkeypatch.setattr("dsnnml.service.tpe_admission.require_tpe_runtime", lambda *a: {})
    monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                        lambda *a, **k: pytest.fail("invalid architecture reached data preview"))
    order = compiled_architecture(tmp_path, 2)["order"]
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    if fault == "mixed_kernel":
        params["hpo"]["search_space"]["kernel_size"] = [3]
    elif fault == "digest":
        params["hpo"]["search_space"]["component_definition"][1]["definition_sha256"] = "0" * 64
    elif fault == "missing_base":
        params.pop("component_definition")
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=fault != "disabled")
    with TestClient(app) as client:
        response = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "invalid"})
        assert response.status_code == (503 if fault == "disabled" else 422), response.text
        assert not app.state.manager._orders.list_runs() and not app.state.manager._futures
