"""Reject invalid frozen acceptance before data workers or Run registration."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_admission as admission
from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager
from tests.service.test_tpe_admission import prepared


def criterion():
    return {"criterion_id": "quality", "metric": "r2", "operator": "gte", "threshold": .8,
            "scope": "end_to_end", "unit": "1", "required": True}


@pytest.mark.parametrize("fault", ["legacy", "null", "metric", "direction", "duplicate", "required", "units"])
def test_invalid_acceptance_never_starts_data_worker_or_registers(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        order["acceptance_criteria"] = [criterion()]
        if fault == "legacy":
            order["acceptance_criteria"] = {"r2": .8}
        elif fault == "null":
            order["acceptance_criteria"] = None
        elif fault == "duplicate":
            order["acceptance_criteria"] *= 2
        elif fault == "units":
            order["data_bindings"]["cnn.training_data"]["metadata"]["variable_units"] = {"y": 1}
        else:
            order["acceptance_criteria"][0][{"metric": "metric", "direction": "operator", "required": "required"}[fault]] = {
                "metric": "unknown_metric", "direction": "lte", "required": 1}[fault]
        before = copy.deepcopy(order)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("invalid acceptance reached data worker"))
        with pytest.raises(ValueError):
            admission.submit(manager, order, idempotency_key="invalid-rules")
        assert order == before and not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("rules", [[], [criterion()]])
def test_valid_acceptance_preview_does_not_rewrite_frozen_rules(tmp_path, monkeypatch, rules):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        order["acceptance_criteria"] = rules
        before = copy.deepcopy(order)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        result = admission.preview(manager, order)
        assert result["configuration_valid"] and order == before
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("runtime_available", [True, False])
def test_http_preflight_sanitizes_invalid_acceptance(tmp_path, monkeypatch, runtime_available):
    from dsnnml.service.tpe_manager import TPERuntimeUnavailable

    # Exercise error sanitization independently of host-specific ownership.
    # The real runtime gate is checked separately; no execution is authorized.
    def runtime(_):
        if not runtime_available:
            raise TPERuntimeUnavailable("private-runtime-detail")
        return {}

    monkeypatch.setattr(admission, "require_tpe_runtime", runtime)
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        order, _, _ = prepared(tmp_path)
        order["acceptance_criteria"] = [{**criterion(), "metric": "private-invalid-value"}]
        response = client.post("/cnn/tpe/preflight/configuration", json={"order": order})
        assert response.status_code == (422 if runtime_available else 503)
        assert response.json()["error"]["code"] == (
            "TPE_CONFIGURATION_INVALID" if runtime_available else "TPE_RUNTIME_UNAVAILABLE")
        assert "private-invalid-value" not in response.text
        assert "private-runtime-detail" not in response.text
        assert not app.state.manager._orders.list_runs()
        assert not app.state.manager._futures
