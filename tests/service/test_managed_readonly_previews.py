"""Standalone read-only HTTP previews must not bypass storage admission."""
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.cnn_publication_support import body as temporal_body
from tests.service.cnn_publication_support import recipe
from tests.service.test_cnn_temporal_dataset_validation import request
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_managed_production_inputs import protected as protected


@pytest.mark.parametrize("specialized", [False, True])
def test_data_preview_refuses_an_unregistered_maintenance_source(tmp_path, protected, specialized):
    body = request(protected)
    original = (protected / "sequence.npz").read_bytes()
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as api:
        url = "/datasets/validate"
        if specialized:
            url = "/component-features/cnn/temporal-data/validate"
            body = {key: body[key] for key in ("artifact", "parameters")}
        response = api.post(url, json=body)
        assert response.status_code == 200, response.text
        assert response.json()["valid"] is False, response.text
        assert "维护任务卷" in response.text
        assert api.get("/jobs").json()["jobs"] == []
    assert (protected / "sequence.npz").read_bytes() == original


@pytest.mark.parametrize("kind", ["source", "graph"])
def test_source_preview_refuses_protected_data_after_positive_control(tmp_path, protected, trained_source, kind):
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    local = temporal_body(ordinary)
    guarded = temporal_body(protected)
    source = trained_source
    with TestClient(create_app(jobs_dir=source.parent)) as api:
        baseline = api.post(f"/jobs/{source.name}/cnn-temporal-source/validate", json=local)
        assert baseline.status_code == 200 and baseline.json()["valid"], baseline.text
        if kind == "graph":
            graph = recipe(source.name, baseline.json()["report"]["source"]["source_identity"],
                           local["parameters"])
            guarded = {"artifact": guarded["artifact"], "recipe_snapshot": graph}
        before = api.get("/jobs").json()
        response = api.post(f"/jobs/{source.name}/cnn-temporal-{kind}/validate", json=guarded)
        assert response.status_code == 200, response.text
        assert response.json()["valid"] is False, response.text
        assert response.json()["report"] is None
        assert api.get("/jobs").json() == before
