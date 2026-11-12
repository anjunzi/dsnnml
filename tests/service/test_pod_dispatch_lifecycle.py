"""CPU/HTTP queue failure and restart closure; not machine power-loss tests."""

from concurrent.futures import Future

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import pod_dispatch_authority as dispatch
from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


def _retry(client, source, key):
    body = {"idempotency_key": key}
    preview = client.post("/jobs/" + source + "/retry/validate", json=body)
    assert preview.status_code == 200 and preview.json()["eligible"], preview.text
    response = client.post("/jobs/" + source + "/retry", json=body)
    assert response.status_code == 202, response.text
    target = response.json()["job_id"]
    result = _wait(client, target)
    assert result["status"] == "succeeded", result
    return target


@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("retained_callback", [False, True])
def test_queue_rejection_fences_late_callback_and_allows_explicit_retry(tmp_path, monkeypatch, make_order, mode, retained_callback):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", execution_mode=mode)) as client:
        manager = client.app.state.manager
        queued = []
        def reject(fn, *args):
            if retained_callback:
                queued.append((fn, args))
            raise RuntimeError("injected queue submission failure")
        body = make_order(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", reject)
            with pytest.raises(RuntimeError, match="queue submission failure"):
                client.post("/production-orders", json=body)
        original = manager._orders.list_runs()[0]
        source = original["job_id"]
        assert original["status"] == "failed"
        assert original[dispatch.FIELD]["state"] == "closed_unlaunched"
        assert original[dispatch.FIELD]["reason"] == "queue_rejected"
        assert "pod_launch_authority" not in original
        for fn, args in queued:
            fn(*args)
        assert manager._orders.get_run(source) == original
        assert client.post("/production-orders", json=body).json()["job_id"] == source
        target = _retry(client, source, "after-queue-failure")
        assert target != source and client.get("/jobs/" + target + "/bundle").status_code == 200
        assert manager._orders.get_run(source) == original


@pytest.mark.parametrize("entered", [False, True])
def test_restart_closes_unused_invocation_and_old_callback_stays_fenced(tmp_path, monkeypatch, entered):
    jobs = tmp_path / "jobs"
    queued = []
    with TestClient(create_app(jobs_dir=jobs)) as client:
        old_manager = client.app.state.manager
        def capture(fn, *args):
            queued.append((fn, args))
            return Future()
        with monkeypatch.context() as patch:
            patch.setattr(old_manager._pool, "submit", capture)
            response = client.post("/production-orders", json=projection_order(tmp_path))
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
        if entered:
            dispatch.enter_worker(old_manager._orders, source, start=True, started_at="fixture-before-invocation")
    # Recreate the service while the original OS owner still exists: closure
    # proves an unused permission was revoked, not that the owner process died.
    with TestClient(create_app(jobs_dir=jobs)) as client:
        repo = client.app.state.manager._orders
        original = repo.get_run(source)
        assert original["status"] == "failed"
        assert original[dispatch.FIELD]["reason"] == "service_restart"
        fn, args = queued.pop()
        fn(*args)
        assert repo.get_run(source) == original
        assert old_manager.get(source)["status"] == "failed"
        assert source not in old_manager._futures
        assert source not in old_manager._cancel_tokens
        assert "pod_launch_authority" not in original
        _retry(client, source, "after-restart")
        assert repo.get_run(source) == original


@pytest.mark.parametrize("already_dequeued", [False, True])
def test_queued_cancellation_closes_without_starting_algorithm(tmp_path, monkeypatch, already_dequeued):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        manager, queued = client.app.state.manager, []
        def capture(fn, *args):
            queued.append((fn, args))
            future = Future()
            if already_dequeued:
                future.set_running_or_notify_cancel()
            return future
        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", capture)
            response = client.post("/production-orders", json=projection_order(tmp_path))
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        canceled = client.post("/jobs/" + source + "/cancel", json={"reason": "test queued cancellation"})
        assert canceled.status_code == 200, canceled.text
        fn, args = queued.pop()
        fn(*args)
        result = client.get("/jobs/" + source).json()
        assert result["status"] == "canceled", result
        stored = manager._orders.get_run(source)
        assert stored[dispatch.FIELD]["state"] == "closed_unlaunched"
        assert "pod_launch_authority" not in stored
        assert client.post("/jobs/" + source + "/retry", json={"idempotency_key": "no"}).status_code == 409


def test_restart_repairs_failed_unlaunched_closure_without_rewriting_error(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        manager = client.app.state.manager
        def reject(*args, **kwargs):
            raise RuntimeError("injected queue rejection")
        def cannot_close(*args, **kwargs):
            raise OSError("injected closure write failure")
        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", reject)
            patch.setattr(dispatch, "close_unlaunched", cannot_close)
            with pytest.raises(RuntimeError, match="queue rejection"):
                client.post("/production-orders", json=projection_order(tmp_path))
        original = manager._orders.list_runs()[0]
        source = original["job_id"]
        assert original["status"] == "failed"
        assert original[dispatch.FIELD]["state"] == "pending"
        preview = client.post("/jobs/" + source + "/retry/validate", json={"idempotency_key": "later"})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
    with TestClient(create_app(jobs_dir=jobs)) as client:
        closed = client.app.state.manager._orders.get_run(source)
        assert closed[dispatch.FIELD]["state"] == "closed_unlaunched"
        assert closed[dispatch.FIELD]["reason"] == "service_restart"
        assert {k: v for k, v in closed.items() if k != dispatch.FIELD} == {
            k: v for k, v in original.items() if k != dispatch.FIELD}
        _retry(client, source, "later")


@pytest.mark.parametrize("already_closed", [False, True])
def test_restart_finishes_unlaunched_cancellation_without_making_it_retryable(tmp_path, monkeypatch, already_closed):
    jobs, queued = tmp_path / "jobs", []
    with TestClient(create_app(jobs_dir=jobs)) as client:
        manager = client.app.state.manager
        def capture(fn, *args):
            queued.append((fn, args))
            future = Future()
            future.set_running_or_notify_cancel()
            return future
        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", capture)
            response = client.post("/production-orders", json=projection_order(tmp_path))
        source = response.json()["job_id"]
        canceled = client.post("/jobs/" + source + "/cancel", json={"reason": "before restart"})
        assert canceled.status_code == 200 and canceled.json()["status"] == "canceling", canceled.text
        if already_closed:
            dispatch.close_unlaunched(manager._orders, source, reason="canceled")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        stored = client.app.state.manager._orders.get_run(source)
        assert stored["status"] == "canceled"
        assert stored["cancel_reason"] == "before restart"
        assert stored["cancel_safe_point"] == "service_restart_unlaunched"
        assert stored[dispatch.FIELD]["state"] == "closed_unlaunched"
        fn, args = queued.pop()
        fn(*args)
        assert manager.get(source)["status"] == "canceled"
        assert client.app.state.manager._orders.get_run(source) == stored
        assert "pod_launch_authority" not in stored
        assert client.post("/jobs/" + source + "/retry", json={"idempotency_key": "no"}).status_code == 409


@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
def test_three_generations_of_queue_rejection_keep_bound_ancestors(tmp_path, monkeypatch, make_order):
    from dsnnml.service.order_repository import _fingerprint

    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        repo, pool = client.app.state.manager._orders, client.app.state.manager._pool
        def reject(*args, **kwargs):
            raise RuntimeError("injected queue rejection")
        with monkeypatch.context() as patch:
            patch.setattr(pool, "submit", reject)
            with pytest.raises(RuntimeError, match="queue rejection"):
                client.post("/production-orders", json=make_order(tmp_path))
        root = repo.list_runs()[0]["job_id"]
        root_record = repo.get_run_with_order(root)
        request = {"idempotency_key": "rejected-retry"}
        with monkeypatch.context() as patch:
            patch.setattr(pool, "submit", reject)
            with pytest.raises(RuntimeError, match="queue rejection"):
                client.post("/jobs/" + root + "/retry", json=request)
        middle = next(run["job_id"] for run in repo.list_runs() if run["job_id"] != root)
        middle_record = repo.get_run_with_order(middle)
        assert middle_record["run"]["pod_retry_claim"]["source_record_sha256"] == _fingerprint(root_record)
        assert middle_record["run"][dispatch.FIELD]["state"] == "closed_unlaunched"
        assert client.post("/jobs/" + root + "/retry", json=request).json()["job_id"] == middle
        target = _retry(client, middle, "third-generation")
        assert repo.get_run(target)["attempt"] == 3
        assert repo.get_run(target)["pod_retry_claim"]["source_record_sha256"] == _fingerprint(middle_record)
        assert repo.get_run_with_order(root) == root_record
        assert repo.get_run_with_order(middle) == middle_record
