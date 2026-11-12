"""Public vector endpoints keep independent operator gates and frozen requests."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_tpe_multi_manager_http_cpu import _assert_http, _wait
from tests.service.test_tpe_multi_public_admission import body_fixture


@pytest.mark.parametrize("legacy_enabled", [False, True])
def test_existing_gates_never_enable_vector_routes_or_capability_work(tmp_path, legacy_enabled):
    def forbidden(*args, **kwargs):
        raise AssertionError("capability or disabled submission executed a job")

    app = create_app(jobs_dir=tmp_path, runner=forbidden, tpe_data_roots=[tmp_path],
                     tpe_submission_enabled=legacy_enabled,
                     tpe_seeded_submission_enabled=legacy_enabled, tpe_seeded_retry_enabled=legacy_enabled)
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(app) as client:
        response = client.get("/capabilities/cnn-tpe-multi")
        assert response.status_code == 200, response.text
        capability = response.json()
        assert capability["contract"] == "cnn-multi-tpe-capabilities-v1"
        for field in ("training_submission_enabled", "failure_retry_enabled", "runtime_checked",
                      "automatic_restart_supported", "standalone_preflight_supported"):
            assert capability[field] is False
        assert capability["submission_endpoint"] == "/cnn/tpe/multi/orders"
        assert capability["retry_endpoint_template"] == "/cnn/tpe/multi/jobs/{job_id}/retry"
        assert "multi_objective" in capability["parameter_schema"]["required"]
        for url, payload in (("/cnn/tpe/multi/orders", body),
                             ("/cnn/tpe/multi/jobs/missing/retry", {"idempotency_key": "retry"})):
            result = client.post(url, json=payload)
            assert result.status_code == 503, result.text
            assert result.json()["error"]["code"] == "TPE_SUBMISSION_DISABLED"
        assert client.get("/jobs").json()["jobs"] == []
        assert not app.state.manager._futures


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU public root and recovery")
@pytest.mark.parametrize("publication_failure", [False, True])
def test_real_public_vector_root_and_delivery_recovery(tmp_path, monkeypatch, publication_failure):
    from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
    from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
    from tests.service import test_tpe_multi_delivery_dispatch as helpers
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_multi_root_dispatch_failures import _publication_failure

    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path],
                     tpe_multi_submission_enabled=True, tpe_multi_retry_enabled=True)
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(app) as client:
        manager = app.state.manager
        with monkeypatch.context() as patch:
            if publication_failure:
                patch.setattr(root_dispatch, "_publication_worker", _publication_failure)
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        source = _assert_http(client, manager, manager._orders, tmp_path / root,
                              "failed" if publication_failure else "succeeded")
        original = _files(tmp_path / root)
        replay = client.post("/cnn/tpe/multi/orders", json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == root and not manager._futures
        retry_body = {"idempotency_key": "http-delivery", "reason": "continue original delivery"}
        retry_url = "/cnn/tpe/multi/jobs/" + root + "/retry"
        if not publication_failure:
            assert client.post(retry_url, json=retry_body).status_code == 409
            return
        for stage, worker in (("verification", helpers._verify), ("preparation", helpers._prepare),
                              ("export", helpers._export), ("publication", helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + stage + "_worker", worker)
        response = client.post(retry_url, json=retry_body)
        assert response.status_code == 202, response.text
        child = response.json()
        assert child["attempt"] == 2 and child["root_job_id"] == child["source_job_id"] == root
        assert not child["idempotent_replay"]
        _wait(manager, child["job_id"])
        final = _assert_http(client, manager, manager._orders, tmp_path / child["job_id"], "succeeded")
        assert final["tpe_finalization"]["reserved_epochs"] == 2
        assert manager.get(root) == source and _files(tmp_path / root) == original
        (tmp_path / "data.npz").write_bytes(b"completed replay cannot inspect changed data")
        replay = client.post(retry_url, json=retry_body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == child["job_id"] and not manager._futures
        assert len(manager.list()) == 2 and _files(tmp_path / root) == original
