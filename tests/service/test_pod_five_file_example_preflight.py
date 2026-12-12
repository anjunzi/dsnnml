"""Five-file example through existing readonly inspection and production preflight."""

import json

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from examples.pod_identification_preflight.prepare_request import build_request


def test_five_file_example_inspection_and_order_do_not_fit_or_register(tmp_path):
    destination = tmp_path / "data"
    request = build_request(destination, trajectories_per_role=2)
    original = {p.name: p.read_bytes() for p in destination.iterdir()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        response = api.post("/pod-identifications/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["design"]["transition_count"] == 6
        assert report["design"]["numerical_prerequisites_verified"]
        assert not report["training_performed"] and not report["full_execution_verified"]
        order = json.loads(original["production-order.json"])
        preview = api.post("/production-orders/validate", json=order)
        assert preview.status_code == 200 and preview.json()["submission_ready"], preview.text
        assert preview.json()["pod_numerical_validation"]["status"] == "passed"
        assert api.get("/jobs").json()["jobs"] == []
        assert api.get("/production-orders").json()["orders"] == []
    assert not (tmp_path / "jobs/.pod-identifications").exists()
    assert {p.name: p.read_bytes() for p in destination.iterdir()} == original
