"""Actual public vector recovery: source evidence, scope and durable replay."""

import os
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service.app import create_app
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_delivery_dispatch_failures import _stage_fault
from tests.service.test_tpe_multi_manager_http_cpu import _assert_http, _wait
from tests.service.test_tpe_multi_public_admission import body_fixture
from tests.service.test_tpe_multi_root_dispatch_failures import (
    _export_failure,
    _publication_failure,
)


def _app(path, *, submission=True):
    return create_app(jobs_dir=path, tpe_data_roots=[path],
                      tpe_multi_submission_enabled=submission, tpe_multi_retry_enabled=True)


def _retry_url(run_id):
    return "/cnn/tpe/multi/jobs/" + run_id + "/retry"


def _reject(response, status, code):
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU source and post-registration HTTP failure")
@pytest.mark.parametrize("queue_error", [ValueError, KeyError, TypeError])
def test_post_registration_422_keeps_one_child_and_replay_never_dispatches(tmp_path, monkeypatch, queue_error):
    """An HTTP validation-shaped error is not proof that registration rolled back."""
    import time

    from tests.service.test_cnn_api import _wait as wait_http

    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    retry = {"idempotency_key": "registered-before-422", "reason": "continue original delivery"}
    with TestClient(_app(tmp_path)) as client:
        with monkeypatch.context() as patch:
            # Real worker and publication logic; collide only with this fixture's file.
            patch.setattr(root_dispatch, "_publication_worker", _publication_failure)
            submitted = client.post("/cnn/tpe/multi/orders", json=body)
            assert submitted.status_code == 202, submitted.text
            root = submitted.json()["job_id"]
            source = wait_http(client, root)
            assert source["status"] == "failed"
            # The public terminal state may precede the test's background owner
            # cleanup. This is synchronization, not stop/recovery authorization.
            deadline = time.monotonic() + 10
            while source["runtime_observation"]["owner_active"]:
                if time.monotonic() >= deadline:
                    raise TimeoutError("owned fixture did not finish its background cleanup")
                time.sleep(.02)
                source = client.get("/jobs/" + root).json()
        source_files = _files(tmp_path / root)

        def reject_executor(*args, **kwargs):
            raise queue_error("owned executor fault: C:/private/operator-secret")

        # Inject only at the standard-library executor boundary, after actual
        # registration. Observe persistence via HTTP, not private repository rows.
        with monkeypatch.context() as patch:
            patch.setattr(client.app.state.manager._pool, "submit", reject_executor)
            rejected = client.post(_retry_url(root), json=retry)
            _reject(rejected, 422, "TPE_SUBMISSION_INVALID")
            assert "operator-secret" not in rejected.text
            jobs = client.get("/jobs").json()["jobs"]
            assert len(jobs) == 2
            child = next(item for item in jobs if item["job_id"] != root)
            assert child["status"] == "pending" and child["attempt"] == 2
            assert child["source_job_id"] == child["root_job_id"] == root
            replay = client.post(_retry_url(root), json=retry)
            assert replay.status_code == 202, replay.text
            identity = replay.json()
            assert identity["idempotent_replay"] and identity["status"] == "pending"
            assert identity["job_id"] == child["job_id"]
            _reject(client.post(_retry_url(root), json={**retry, "reason": "changed"}),
                    409, "ORDER_CONFLICT")
        assert client.get("/jobs/" + root).json() == source
        assert client.get("/jobs/" + child["job_id"]).json()["status"] == "pending"
        assert _files(tmp_path / root) == source_files

    # No new training request: a committed replay remains readable after service
    # reopening without reading changed data or granting a new directory scope.
    (tmp_path / "data.npz").write_bytes(b"changed only in this owned fixture")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[unrelated], tpe_multi_retry_enabled=True)
    with TestClient(app) as client:
        def never_dispatch(*args, **kwargs):
            raise AssertionError("committed replay attempted executor submission")

        with monkeypatch.context() as patch:
            patch.setattr(client.app.state.manager._pool, "submit", never_dispatch)
            replay = client.post(_retry_url(root), json=retry)
            assert replay.status_code == 202 and replay.json() == identity
        assert len(client.get("/jobs").json()["jobs"]) == 2
        assert client.get("/jobs/" + child["job_id"]).json()["status"] == "pending"
        assert client.get("/jobs/" + root).json() == source
        assert _files(tmp_path / root) == source_files


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU failure and public recovery admission")
@pytest.mark.parametrize("queue_error", [RuntimeError, FileNotFoundError])
def test_public_recovery_scope_tamper_and_queue_failure_preserve_identity(tmp_path, monkeypatch, queue_error):
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    open_file = Path.open

    def forbid_data_read(path, *args, **kwargs):
        if path.name == "data.npz":
            raise AssertionError("unauthorized or replayed HTTP request read data")
        return open_file(path, *args, **kwargs)

    with TestClient(_app(tmp_path)) as client:
        manager = client.app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_publication_worker", _publication_failure)
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        source = _assert_http(client, manager, manager._orders, tmp_path / root, "failed")
        original = _files(tmp_path / root)
        retry = {"idempotency_key": "retry-original", "reason": "continue delivery"}
        client.app.state.tpe_data_roots = [unrelated]
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", forbid_data_read)
            _reject(client.post(_retry_url(root), json=retry), 403, "TPE_DATA_ACCESS_DENIED")
        client.app.state.tpe_data_roots = [tmp_path]
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert not list(tmp_path.glob("retry-*"))

        path = tmp_path / root / "order.json"
        original_order = path.read_bytes()
        path.write_bytes(b"{}")
        try:
            _reject(client.post(_retry_url(root), json=retry), 422, "TPE_SUBMISSION_INVALID")
            assert len(client.get("/jobs").json()["jobs"]) == 1
            assert not list(tmp_path.glob("retry-*"))
        finally:
            path.write_bytes(original_order)
        assert _files(tmp_path / root) == original
        submissions = []

        def reject_executor(*args, **kwargs):
            submissions.append(True)
            raise queue_error("test queue rejected: C:/private/operator-secret")

        # Only the standard-library queue boundary fails; registration and all
        # ancestry/data/queue checks still use the actual implementation.
        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", reject_executor)
            response = client.post(_retry_url(root), json=retry)
            _reject(response, 500, "TPE_SUBMISSION_FAILED")
            assert "operator-secret" not in response.text
            replay = client.post(_retry_url(root), json=retry)
            assert replay.status_code == 202, replay.text
        child = replay.json()
        assert child["idempotent_replay"] and child["status"] == "pending" and child["attempt"] == 2
        assert len(submissions) == 1 and not manager._futures and not manager._cancel_tokens
        assert child["source_job_id"] == child["root_job_id"] == root
        assert len(client.get("/jobs").json()["jobs"]) == 2
        _reject(client.post(_retry_url(root), json={**retry, "reason": "changed"}), 409, "ORDER_CONFLICT")
        assert manager.get(root) == source and _files(tmp_path / root) == original

    (tmp_path / "data.npz").write_bytes(b"changed after committed queue rejection")
    with TestClient(_app(tmp_path)) as client:
        client.app.state.tpe_data_roots = [unrelated]
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", forbid_data_read)
            replay = client.post(_retry_url(root), json=retry)
            assert replay.status_code == 202 and replay.json() == child
        manager = client.app.state.manager
        assert len(client.get("/jobs").json()["jobs"]) == 2
        assert not manager._futures and not manager._cancel_tokens
        assert manager.get(root) == source and _files(tmp_path / root) == original


@pytest.mark.skipif(os.name != "nt", reason="Actual public multigeneration delivery recovery")
def test_public_third_generation_after_import_failure_rechecks_all_ancestors(tmp_path, monkeypatch):
    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(_app(tmp_path)) as client:
        manager = client.app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_export_worker", _export_failure)
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        source = _assert_http(client, manager, manager._orders, tmp_path / root, "failed")
        originals = {root: (source, _files(tmp_path / root))}
        with monkeypatch.context() as patch:
            patch.setattr(recovery_dispatch, "_preparation_worker", partial(_stage_fault, stage="preparation"))
            response = client.post(_retry_url(root), json={"idempotency_key": "import-second"})
            assert response.status_code == 202, response.text
            second = response.json()["job_id"]
            _wait(manager, second)
        parent = _assert_http(client, manager, manager._orders, tmp_path / second, "failed")
        bill = parent["tpe_preparation_settlement"]
        assert bill["phase"] == "interrupted" and bill["reserved_epochs"] == 2
        assert bill["charged_seconds"] > source["tpe_export_settlement"]["charged_seconds"]
        assert list((tmp_path / second / "tpe-delivery-recovery").rglob("*.pt"))
        originals[second] = (parent, _files(tmp_path / second))

    # Restart with only recovery enabled; this cannot enable new root orders.
    with TestClient(_app(tmp_path, submission=False)) as client:
        manager = client.app.state.manager
        assert not manager._futures
        _reject(client.post("/cnn/tpe/multi/orders", json=body), 503, "TPE_SUBMISSION_DISABLED")
        retry = {"idempotency_key": "third", "reason": "import again from proven ancestor"}
        path = tmp_path / root / "order.json"
        original_order = path.read_bytes()
        path.write_bytes(b"{}")
        try:
            _reject(client.post(_retry_url(second), json=retry), 422, "TPE_SUBMISSION_INVALID")
            assert len(client.get("/jobs").json()["jobs"]) == 2
        finally:
            path.write_bytes(original_order)
        for stage, worker in (("verification", recovery_helpers._verify), ("preparation", recovery_helpers._prepare),
                              ("export", recovery_helpers._export), ("publication", recovery_helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + stage + "_worker", worker)
        response = client.post(_retry_url(second), json=retry)
        assert response.status_code == 202, response.text
        target = response.json()
        assert not target["idempotent_replay"] and target["attempt"] == 3
        assert target["source_job_id"] == second and target["root_job_id"] == root
        _wait(manager, target["job_id"])
        final = _assert_http(client, manager, manager._orders, tmp_path / target["job_id"], "succeeded")
        cost = final["tpe_finalization"]
        assert cost["reserved_epochs"] == 2 and cost["charged_seconds"] > bill["charged_seconds"]
        assert 0 < cost["remaining_seconds"] < bill["remaining_seconds"]
        assert cost["charged_seconds"] + cost["remaining_seconds"] == pytest.approx(120)
        evidence = final["tpe_delivery_recovery"]["evidence"]
        assert evidence["search_run_id"] == evidence["checkpoint_run_id"] == root
        replay = client.post(_retry_url(second), json=retry)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == target["job_id"]
        for name, (record, files) in originals.items():
            assert manager.get(name) == record and _files(tmp_path / name) == files
        assert len(client.get("/jobs").json()["jobs"]) == 3
        assert not manager._futures and not manager._cancel_tokens


@pytest.mark.skipif(os.name != "nt", reason="Actual failed CPU source and missing proof HTTP rejection")
def test_public_training_failure_missing_stop_and_changed_data_never_register(tmp_path, monkeypatch):
    from tests.service.test_tpe_multi_retry_plan import _stop

    body = body_fixture(tmp_path).model_dump(exclude_unset=True)
    with TestClient(_app(tmp_path)) as client:
        manager = client.app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_search_worker", partial(_stop, completed=False))
            response = client.post("/cnn/tpe/multi/orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            _wait(manager, root)
        source = _assert_http(client, manager, manager._orders, tmp_path / root, "failed")
        original = _files(tmp_path / root)
        proof = tmp_path / root / "tpe-supervised-exit.json"
        missing = proof.with_suffix(".withheld")
        proof.rename(missing)
        try:
            response = client.post(_retry_url(root), json={"idempotency_key": "must-not-register"})
            _reject(response, 422, "TPE_SUBMISSION_INVALID")
            assert len(client.get("/jobs").json()["jobs"]) == 1
        finally:
            missing.rename(proof)
        data = tmp_path / "data.npz"
        original_data = data.read_bytes()
        data.write_bytes(b"not the frozen dataset")
        try:
            _reject(client.post(_retry_url(root), json={"idempotency_key": "must-not-register"}),
                    422, "TPE_SUBMISSION_INVALID")
        finally:
            data.write_bytes(original_data)
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert manager.get(root) == source and _files(tmp_path / root) == original
        assert not manager._futures and not manager._cancel_tokens and not list(tmp_path.glob("retry-*"))
