"""HTTP configuration preflight must not accidentally open TPE admission."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.tpe_preflight import TPEPreflightError
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared

URL = "/cnn/tpe/preflight/configuration"


@pytest.mark.skipif(os.name != "nt", reason="Actual approved local runtime")
def test_http_configuration_preview_does_not_authorize_submission(tmp_path):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        order, _, root = prepared(tmp_path)
        (tmp_path / "data.npz").unlink()
        files = _files(root)
        response = client.post(URL, json={"order": order})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["configuration_valid"] is True
        assert result["data_validation"] == "not_performed"
        assert result["dispatch_authorized"] is result["writes_performed"] is False
        assert _files(root) == files
        # Public production admission still rejects the TPE sampler, even
        # after a successful observation; no preview ticket can bypass it.
        response = client.post("/production-orders", json={**order, "idempotency_key": "not-authorized"})
        assert response.status_code in (400, 422), response.text
        assert not app.state.manager._orders.list_runs() and not app.state.manager._futures


@pytest.mark.parametrize("body", [{}, {"order": None}, {"order": {}, "execute": True}, {"order": {}}])
def test_http_bad_requests_never_register(tmp_path, body):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        response = client.post(URL, json=body)
        assert response.status_code == 422
        assert response.json()["error"]["code"] in {"REQUEST_VALIDATION_FAILED", "TPE_CONFIGURATION_INVALID"}
        assert not app.state.manager._orders.list_runs()


@pytest.mark.parametrize("code,status", [("TPE_RUNTIME_UNAVAILABLE", 503), ("TPE_PREFLIGHT_FAILED", 500)])
def test_http_stable_error_mapping(tmp_path, monkeypatch, code, status):
    from dsnnml.service import tpe_preflight_api

    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        def fail(*a):
            raise TPEPreflightError(code) from OSError("private-local-path")

        monkeypatch.setattr(tpe_preflight_api, "configuration_preflight", fail)
        response = client.post(URL, json={"order": {}})
        assert response.status_code == status and response.json()["error"]["code"] == code
        assert "private-local-path" not in response.text
        assert not app.state.manager._orders.list_runs()


def test_openapi_describes_previews_without_submit_route(tmp_path):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()
        operation = schema["paths"][URL]["post"]
        # The app adds shared 404/405 response documentation to every route.
        assert set(operation["responses"]) == {"200", "404", "405", "422", "500", "503"}
        result = schema["components"]["schemas"]["TPEConfigurationPreview"]
        assert result["properties"]["dispatch_authorized"]["const"] is False
        assert result["properties"]["data_validation"]["const"] == "not_performed"
        assert result["properties"]["writes_performed"]["description_zh"]
        assert "/cnn/tpe/preflight/data" in schema["paths"]
        assert "/cnn/tpe/submit" not in schema["paths"]


def test_data_http_disabled_without_operator_roots(tmp_path, monkeypatch):
    from dsnnml.service import tpe_preflight_api

    app = create_app(jobs_dir=tmp_path)
    monkeypatch.setattr(tpe_preflight_api, "data_preflight", lambda *a, **k: pytest.fail("disabled preview started"))
    with TestClient(app) as client:
        response = client.post("/cnn/tpe/preflight/data", json={"order": {}})
        assert response.status_code == 503 and response.json()["error"]["code"] == "TPE_DATA_PREVIEW_DISABLED"
        assert not app.state.manager._orders.list_runs()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned data HTTP observation")
@pytest.mark.parametrize("allowed", [True, False])
def test_data_http_operator_scope_and_real_observation(tmp_path, monkeypatch, allowed):
    approved = tmp_path if allowed else tmp_path / "other"
    approved.mkdir(exist_ok=True)
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[approved])
    with TestClient(app) as client:
        order, _, root = prepared(tmp_path)
        files = _files(root)
        if not allowed:
            monkeypatch.setattr("dsnnml.service.tpe_data_preview.run_owned_preview",
                                lambda *a, **k: pytest.fail("denied source launched child"))
        response = client.post("/cnn/tpe/preflight/data", json={"order": order})
        if allowed:
            assert response.status_code == 200, response.text
            report = response.json()
            assert report["process_stopped"] and report["data_validation"] == "observed_valid"
            assert not report["dispatch_authorized"] and not report["data_identity_reserved"]
        else:
            assert response.status_code == 403 and response.json()["error"]["code"] == "TPE_DATA_ACCESS_DENIED"
            assert str(tmp_path) not in response.text
        assert _files(root) == files and not app.state.manager._orders.list_runs()


@pytest.mark.parametrize("extra", [{"allowed_roots": []}, {"timeout_seconds": True}, {"timeout_seconds": 46}])
def test_data_http_cannot_override_scope_or_timeout(tmp_path, extra):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        response = client.post("/cnn/tpe/preflight/data", json={"order": {}, **extra})
        assert response.status_code == 422 and not app.state.manager._orders.list_runs()


@pytest.mark.parametrize("configured", [False, True])
def test_capabilities_are_readonly_do_not_expose_roots_or_claim_execution(tmp_path, monkeypatch, configured):
    from dsnnml.service import tpe_preflight_api

    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path] if configured else None)
    with TestClient(app) as client:
        def forbidden(*a, **k):
            pytest.fail("capabilities performed preflight or runtime inspection")

        monkeypatch.setattr(tpe_preflight_api, "configuration_preflight", forbidden)
        monkeypatch.setattr(tpe_preflight_api, "data_preflight", forbidden)
        monkeypatch.setattr("dsnnml.service.tpe_manager.require_tpe_runtime", forbidden)
        before = _files(tmp_path)
        response = client.get("/capabilities/cnn-tpe")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["data_directories_configured"] is configured
        assert result["runtime_checked"] is result["training_submission_enabled"] is False
        assert result["training_submission_supported"] is True and result["failure_retry_supported"] is True
        assert result["failure_retry_enabled"] is False
        assert result["http_cancellation_supported"] is result["client_disconnect_cancels"] is False
        assert result["max_timeout_seconds"] == 45 and result["default_timeout_seconds"] == 30
        assert result["parameter_schema"]["properties"]["sampler"]["const"] == "tpe"
        assert result["parameter_schema"]["properties"]["max_trials"]["description_zh"]
        assert str(tmp_path) not in response.text and "allowed_roots" not in response.text
        assert _files(tmp_path) == before and not app.state.manager._orders.list_runs()
        assert client.get("/capabilities/cnn-tpe").json() == result
