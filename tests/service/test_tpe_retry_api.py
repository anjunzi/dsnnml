"""Dedicated HTTP recovery preserves failed source and idempotent child."""

import json
import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared


@pytest.mark.parametrize("mode,status,code", [("disabled", 503, "TPE_SUBMISSION_DISABLED"),
    ("missing", 404, "JOB_NOT_FOUND"), ("running", 409, "TPE_RETRY_NOT_AVAILABLE"),
    ("other", 409, "TPE_RETRY_NOT_AVAILABLE")])
def test_retry_rejects_unavailable_source(tmp_path, monkeypatch, mode, status, code):
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=mode != "disabled")
    with TestClient(app) as client:
        if mode in {"running", "other"}:
            monkeypatch.setattr(app.state.manager._orders, "get_run", lambda *a: {
                "status": "running" if mode == "running" else "failed",
                "internal_execution_contract": "cnn-tpe-order-v1" if mode == "running" else "other"})
        response = client.post("/cnn/tpe/jobs/source/retry", json={"idempotency_key": "one"})
        assert response.status_code == status and response.json()["error"]["code"] == code
        assert not app.state.manager._orders.list_runs()


@pytest.mark.parametrize("body", [{}, {"idempotency_key": " "}, {"idempotency_key": "x", "epochs": 1}])
def test_retry_http_rejects_parameter_overrides(tmp_path, body):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        assert client.post("/cnn/tpe/jobs/source/retry", json=body).status_code == 422
        assert not app.state.manager._orders.list_runs()


@pytest.mark.skipif(os.name != "nt", reason="Real minimal CPU HTTP recovery")
def test_real_http_failed_training_retry_and_replay(tmp_path, monkeypatch):
    from dsnnml.service import tpe_root_dispatch
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        order, _, _ = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        monkeypatch.setattr(tpe_root_dispatch, "_search_worker", _partial_tpe_failure)
        response = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "root"})
        assert response.status_code == 202, response.text
        source_id = response.json()["job_id"]
        manager = app.state.manager
        with manager._lock:
            future = manager._futures[source_id]
        future.result(timeout=180)
        source = manager._orders.get_run_with_order(source_id)
        assert client.get("/jobs/" + source_id).json()["status"] == "failed"
        files = _files(manager.jobs_dir / source_id)
        url = "/cnn/tpe/jobs/" + source_id + "/retry"
        body = {"idempotency_key": "recover", "reason": "continue"}
        response = client.post(url, json=body)
        assert response.status_code == 202, response.text
        child = response.json()
        assert child["source_job_id"] == child["root_job_id"] == source_id and child["attempt"] == 2
        assert not child["idempotent_replay"]
        with manager._lock:
            future = manager._futures[child["job_id"]]
        future.result(timeout=600)
        final = client.get("/jobs/" + child["job_id"]).json()
        assert final["status"] == "succeeded"
        card = client.get("/jobs/" + child["job_id"] + "/card")
        assert card.status_code == 200 and card.json()["acceptance"] == final["acceptance"]
        repeated = client.post(url, json=body)
        assert repeated.status_code == 202 and repeated.json()["idempotent_replay"]
        assert repeated.json()["job_id"] == child["job_id"]
        assert client.post(url, json={**body, "reason": "changed"}).status_code == 409
        assert manager._orders.get_run_with_order(source_id) == source and _files(manager.jobs_dir / source_id) == files
        assert len(manager._orders.list_runs()) == 2 and not manager._futures
        caps = client.get("/capabilities/cnn-tpe").json()
        assert caps["failure_retry_supported"] and caps["failure_retry_enabled"]


@pytest.mark.skipif(os.name != "nt", reason="Real owned HTTP delivery recovery")
@pytest.mark.parametrize("stage", ["export", "publication"])
def test_real_http_delivery_recovery_never_retrains(tmp_path, monkeypatch, stage):
    from dsnnml.service import tpe_delivery_dispatch, tpe_root_dispatch
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify
    from tests.service.test_tpe_root_dispatch import _fail_export, _fail_publication

    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        order, _, _ = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        monkeypatch.setattr(tpe_root_dispatch, "_export_worker" if stage == "export" else "_publication_worker",
                            _fail_export if stage == "export" else _fail_publication)
        response = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "delivery-root"})
        assert response.status_code == 202, response.text
        source_id = response.json()["job_id"]
        manager = app.state.manager
        with manager._lock:
            future = manager._futures[source_id]
        future.result(timeout=180)
        source = manager._orders.get_run_with_order(source_id)
        assert source["run"]["status"] == "failed" and "tpe_export_settlement" in source["run"]
        source_files = _files(manager.jobs_dir / source_id)
        # Existing real-child probes prohibit optimizer updates everywhere;
        # verification/import/publication additionally prohibit ONNX export.
        for name, worker in (("_verification_worker", _verify), ("_preparation_worker", _prepare),
                             ("_export_worker", _export), ("_publication_worker", _publish)):
            monkeypatch.setattr(tpe_delivery_dispatch, name, worker)
        url = "/cnn/tpe/jobs/" + source_id + "/retry"
        body = {"idempotency_key": "delivery-retry", "reason": "recover delivery"}
        response = client.post(url, json=body)
        assert response.status_code == 202, response.text
        child = response.json()
        assert not child["idempotent_replay"] and child["attempt"] == 2
        with manager._lock:
            future = manager._futures[child["job_id"]]
        future.result(timeout=600)
        final = manager._orders.get_run(child["job_id"])
        assert client.get("/jobs/" + child["job_id"]).json()["status"] == "succeeded"
        bill = final["tpe_recovery_export_settlement"]
        assert bill["settlement_performed"] and bill["phase"] == "exported"
        assert bill["charged_seconds"] > source["run"]["tpe_export_settlement"]["charged_seconds"]
        card = client.get("/jobs/" + child["job_id"] + "/card")
        assert card.status_code == 200 and card.json()["acceptance"] == final["acceptance"]
        assert client.get("/jobs/" + child["job_id"] + "/model").status_code == 200
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("delivery replay observed data"))
        replay = client.post(url, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == child["job_id"]
        assert _files(manager.jobs_dir / source_id) == source_files
        assert manager._orders.get_run_with_order(source_id) == source
        assert not manager._futures and not manager._cancel_tokens
        assert len(manager._orders.list_runs()) == 2


@pytest.mark.skipif(os.name != "nt", reason="Real owned HTTP third-generation recovery")
@pytest.mark.parametrize("stage", ["preparation", "training"])
def test_real_http_third_generation_after_recovery_failure(tmp_path, monkeypatch, stage):
    from dsnnml.service import tpe_root_dispatch, tpe_training_dispatch
    from dsnnml.service.tpe_retry_reservation import FIELD
    from tests.service.test_tpe_retry_preparation_supervision import _preparation_failed
    from tests.service.test_tpe_supervision import _partial_tpe_failure, _retry_worker_failed

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager

        def finish(response):
            assert response.status_code == 202, response.text
            run_id = response.json()["job_id"]
            with manager._lock:
                future = manager._futures[run_id]
            future.result(timeout=600)
            return run_id, manager._orders.get_run_with_order(run_id)

        with monkeypatch.context() as fault:
            fault.setattr(tpe_root_dispatch, "_search_worker", _partial_tpe_failure)
            root_id, root = finish(client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "root"}))
        assert client.get("/jobs/" + root_id).json()["status"] == "failed"
        root_files = _files(manager.jobs_dir / root_id)
        root_url = "/cnn/tpe/jobs/" + root_id + "/retry"
        second_body = {"idempotency_key": "second", "reason": "resume root"}
        with monkeypatch.context() as fault:
            fault.setattr(tpe_training_dispatch, "_preparation_worker" if stage == "preparation" else "_training_worker",
                          _preparation_failed if stage == "preparation" else _retry_worker_failed)
            second_id, second = finish(client.post(root_url, json=second_body))
        assert client.get("/jobs/" + second_id).json()["status"] == "failed"
        bill = second["run"]["tpe_retry_preparation_settlement" if stage == "preparation" else "tpe_supervised_settlement"]
        assert bill["phase"] == "failed" and bill["settlement_performed"]
        if stage == "preparation":
            assert bill["stage"] == "preparation"
        else:
            assert "owned cooperative worker failure" in second["run"]["error"]
        root_evidence = json.loads((manager.jobs_dir / root_id /
                                    "tpe-root-failure-completion/entry.json").read_text())["evidence"]
        assert bill["charged_seconds"] > root_evidence["charged_seconds"]
        second_files = _files(manager.jobs_dir / second_id)
        second_url = "/cnn/tpe/jobs/" + second_id + "/retry"
        third_body = {"idempotency_key": "third", "reason": "resume after " + stage + " failure"}
        third_id, third = finish(client.post(second_url, json=third_body))
        assert client.get("/jobs/" + third_id).json()["status"] == "succeeded"
        run = third["run"]
        assert run["attempt"] == 3 and run["source_job_id"] == second_id and run["root_job_id"] == root_id
        authority = run[FIELD]["plan"]["authority"]
        assert authority["source_run_id"] == second_id
        # An omitted override means the direct failed source owns the checkpoint.
        assert authority.get("checkpoint_source_run_id", authority["source_run_id"]) == (
            root_id if stage == "preparation" else second_id)
        assert authority["charged_seconds"] == bill["charged_seconds"]
        assert authority["reserved_epochs"] == bill["reserved_epochs"]
        assert run["tpe_supervised_settlement"]["charged_seconds"] > bill["charged_seconds"]
        assert client.get("/jobs/" + third_id + "/card").status_code == 200
        assert client.get("/jobs/" + third_id + "/model").status_code == 200
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay observed data"))
        for url, body, expected in ((root_url, second_body, second_id), (second_url, third_body, third_id)):
            replay = client.post(url, json=body)
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert replay.json()["job_id"] == expected
        for ancestor_id, snapshot, files in ((root_id, root, root_files), (second_id, second, second_files)):
            assert manager._orders.get_run_with_order(ancestor_id) == snapshot
            assert _files(manager.jobs_dir / ancestor_id) == files
        assert len(manager._orders.list_runs()) == 3
        assert not manager._futures and not manager._cancel_tokens
