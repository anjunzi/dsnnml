"""Implemented single-seed HTTP is distinct from still-internal seeded TPE."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_submission_api
from dsnnml.service.app import create_app
from tests.service.test_tpe_seed_order import order_fixture


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("enabled", [False, True])
def test_internal_seeded_order_never_reaches_public_admission(tmp_path, monkeypatch, dimension, enabled):
    order = order_fixture(tmp_path, dimension)
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path] if enabled else [],
                     tpe_submission_enabled=enabled)

    def forbidden(*args, **kwargs):
        pytest.fail("internal seeded request reached public admission")
    monkeypatch.setattr(tpe_submission_api, "submit_configured", forbidden)
    with TestClient(app) as client:
        capabilities = client.get("/capabilities/cnn-tpe")
        assert capabilities.status_code == 200
        info = capabilities.json()
        assert info["training_submission_supported"] is True
        assert info["training_submission_enabled"] is enabled
        assert info["failure_retry_enabled"] is enabled
        assert info["submission_endpoint"] == "/cnn/tpe/orders"
        assert info["runtime_checked"] is False
        assert "repetitions" not in info["parameter_schema"]["properties"]
        assert info["parameter_schema"]["additionalProperties"] is False
        response = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "internal-only"})
        assert response.status_code == 422
        assert not app.state.manager._orders.list_runs()
        assert not app.state.manager._futures
