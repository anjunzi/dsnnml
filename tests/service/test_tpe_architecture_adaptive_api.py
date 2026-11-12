"""Generated full-architecture samples reach real post-startup HTTP delivery."""

import json
import os

import numpy as np
import onnxruntime as ort
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from scripts.generate_cnn_nd_samples import arrays
from scripts.generate_cnn_tpe_architecture_samples import generate


@pytest.mark.skipif(os.name != "nt", reason="Owned CPU adaptive architecture HTTP")
@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_generated_adaptive_architecture_http_uses_third_distinct_definition(tmp_path, dimension):
    sample = generate(tmp_path / "sample", dimension, adaptive=True)
    request = json.loads((sample / "submit.json").read_text(encoding="utf-8"))
    preview = json.loads((sample / "preflight.json").read_text(encoding="utf-8"))
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[sample], tpe_submission_enabled=True)
    with TestClient(app) as client:
        checked = client.post("/cnn/tpe/preflight/data", json=preview)
        assert checked.status_code == 200, checked.text
        submitted = client.post("/cnn/tpe/orders", json=request)
        assert submitted.status_code == 202, submitted.text
        run_id = submitted.json()["job_id"]
        manager = app.state.manager
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=600)
        state = client.get("/jobs/" + run_id).json()
        assert state["status"] == "succeeded", state
        journal = json.loads(sorted((manager.jobs_dir / run_id / "tpe/journal").glob("*.json"))[-1].read_text())
        completed = [e for e in journal["history"] if e["kind"] == "completed"]
        assert len(completed) == len(journal["receipts"]) == 3
        assert len({e["params"]["component_definition"]["definition_sha256"] for e in completed}) == 3
        assert journal["spec"]["startup_trials"] == 2 and completed[-1]["number"] >= 2
        selected = min(journal["receipts"], key=lambda r: (r["record"]["best_val_loss"], r["record"]["trial"]))
        card = client.get("/jobs/" + run_id + "/card")
        assert card.status_code == 200
        assert card.json()["extra"]["component_definition"] == selected["record"]["parameters"]["component_definition"]
        model = client.get("/jobs/" + run_id + "/model")
        assert model.status_code == 200
        session = ort.InferenceSession(model.content, providers=["CPUExecutionProvider"])
        result = session.run(None, {"grids": arrays(dimension)["test_grids"].reshape(5, -1)})[0]
        assert result.shape == (5, 2) and np.isfinite(result).all()
        assert len(manager._orders.list_runs()) == 1 and not manager._futures and not manager._cancel_tokens
