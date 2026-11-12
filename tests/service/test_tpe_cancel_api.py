"""Real HTTP cancellation at an owned export/publication boundary."""

import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared


def _wait_for_http_cancel_in_training(context):
    from dataclasses import replace

    from dsnnml.service.tpe_root_dispatch import _search_worker

    class WaitAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            context.cancellation_token.raise_if_requested(point)
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    # Test synchronization is outside all Run evidence directories.
                    marker = context.runtime.local_workspace().parent.parent / "training-ready"
                    marker.write_text("first epoch completed", encoding="utf-8")
                    deadline = time.monotonic() + 30
                    while time.monotonic() < deadline:
                        context.cancellation_token.raise_if_requested(point)
                        time.sleep(.02)
                    raise AssertionError("HTTP cancellation did not reach training worker")

    return _search_worker(replace(context, cancellation_token=WaitAfterEpoch()))


@pytest.mark.skipif(os.name != "nt", reason="Real Windows owned training cancellation")
def test_http_cancel_reaches_training_child_and_closes(tmp_path, monkeypatch):
    import json

    from dsnnml.service import tpe_root_dispatch as dispatch

    monkeypatch.setattr(dispatch, "_search_worker", _wait_for_http_cancel_in_training)
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        order, _, _ = prepared(tmp_path)
        submitted = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "training-cancel"})
        assert submitted.status_code == 202, submitted.text
        run_id = submitted.json()["job_id"]
        with manager._lock:
            future = manager._futures[run_id]
        deadline = time.monotonic() + 60
        marker = tmp_path / "training-ready"
        while not marker.exists() and not future.done() and time.monotonic() < deadline:
            time.sleep(.02)
        response = client.post("/jobs/" + run_id + "/cancel", json={"reason": "stop during training"})
        assert marker.exists(), "training worker did not reach the post-epoch safe point"
        assert response.status_code == 200 and response.json()["cancel_requested"]
        future.result(timeout=180)
        final = manager._orders.get_run(run_id)
        assert final["status"] == client.get("/jobs/" + run_id).json()["status"] == "canceled"
        root = manager.jobs_dir / run_id
        stopped = json.loads((root / "tpe-supervised-exit.json").read_text())
        assert stopped["stopped"]["tree"]["active_processes"] == 0
        assert stopped["stopped"]["timed_out"] is False
        assert "tpe_export_settlement" not in final and "tpe_completion" not in final
        assert client.get("/jobs/" + run_id + "/model").status_code == 409
        assert not manager._futures and not manager._cancel_tokens
        assert len(manager._orders.list_runs()) == 1


@pytest.mark.skipif(os.name != "nt", reason="Real Windows owned CPU lifecycle")
def test_http_cancel_after_export_closes_without_publication(tmp_path, monkeypatch):
    from dsnnml.service import tpe_root_dispatch as dispatch

    reached, release = threading.Event(), threading.Event()
    settle = dispatch.settle_export_supervision

    def pause_after_export(*args, **kwargs):
        result = settle(*args, **kwargs)
        reached.set()
        if not release.wait(30):
            raise AssertionError("test did not release export boundary")
        return result

    monkeypatch.setattr(dispatch, "settle_export_supervision", pause_after_export)
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        order, _, _ = prepared(tmp_path)
        body = {**order, "idempotency_key": "cancel-root"}
        try:
            submitted = client.post("/cnn/tpe/orders", json=body)
            assert submitted.status_code == 202, submitted.text
            run_id = submitted.json()["job_id"]
            url = "/jobs/" + run_id
            with manager._lock:
                future = manager._futures[run_id]
            assert reached.wait(90), "real export did not reach the cancellation boundary"
            before = manager._orders.get_run(run_id)
            assert before["status"] == "running"
            response = client.post(url + "/cancel", json={"reason": "HTTP boundary stop"})
            assert response.status_code == 200, response.text
            assert response.json()["cancel_requested"] is True
            assert response.json()["status"] == "running"
            assert manager._orders.get_run(run_id) == before
            assert (manager.jobs_dir / run_id / "cancel-request.json").is_file()
        finally:
            release.set()
        future.result(timeout=180)
        final = manager._orders.get_run(run_id)
        assert final["status"] == client.get(url).json()["status"] == "canceled"
        assert final["tpe_export_settlement"]["settlement_performed"]
        assert "tpe_publication" not in final and "tpe_completion" not in final
        assert not manager._futures and not manager._cancel_tokens
        files = _files(manager.jobs_dir / run_id)
        assert client.get(url + "/card").status_code == 409
        assert client.get(url + "/model").status_code == 409
        retry = client.post("/cnn/tpe/jobs/" + run_id + "/retry", json={"idempotency_key": "invalid-retry"})
        assert retry.status_code == 409 and retry.json()["error"]["code"] == "TPE_RETRY_NOT_AVAILABLE"
        assert client.post(url + "/cancel", json={}).status_code == 409
        replay = client.post("/cnn/tpe/orders", json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == run_id and replay.json()["status"] == "canceled"
        assert len(manager._orders.list_runs()) == 1
        assert manager._orders.get_run(run_id) == final
        assert _files(manager.jobs_dir / run_id) == files


@pytest.mark.skipif(os.name != "nt", reason="Real owned CPU retry cancellation")
@pytest.mark.parametrize("kind", ["training", "delivery"])
def test_http_retry_cancel_preserves_failed_source(tmp_path, monkeypatch, kind):
    from dsnnml.service import tpe_delivery_dispatch, tpe_root_dispatch, tpe_training_dispatch
    from tests.service.test_tpe_root_dispatch import _fail_export
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    dispatch = tpe_training_dispatch if kind == "training" else tpe_delivery_dispatch
    settle_name = "settle_export_supervision" if kind == "training" else "settle_recovery_export_supervision"
    bill_field = "tpe_export_settlement" if kind == "training" else "tpe_recovery_export_settlement"
    settle = getattr(dispatch, settle_name)
    reached, release = threading.Event(), threading.Event()

    def pause_after_export(*args, **kwargs):
        result = settle(*args, **kwargs)
        reached.set()
        if not release.wait(30):
            raise AssertionError("retry export boundary was not released")
        return result

    monkeypatch.setattr(dispatch, settle_name, pause_after_export)
    monkeypatch.setattr(tpe_root_dispatch, "_search_worker" if kind == "training" else "_export_worker",
                        _partial_tpe_failure if kind == "training" else _fail_export)
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        order, _, _ = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        submitted = client.post("/cnn/tpe/orders", json={**order, "idempotency_key": "source"})
        assert submitted.status_code == 202, submitted.text
        source_id = submitted.json()["job_id"]
        with manager._lock:
            source_future = manager._futures[source_id]
        source_future.result(timeout=180)
        source = manager._orders.get_run_with_order(source_id)
        assert source["run"]["status"] == "failed"
        source_files = _files(manager.jobs_dir / source_id)
        retry_url = "/cnn/tpe/jobs/" + source_id + "/retry"
        body = {"idempotency_key": "child", "reason": "cancel recovery"}
        try:
            retried = client.post(retry_url, json=body)
            assert retried.status_code == 202, retried.text
            child_id = retried.json()["job_id"]
            with manager._lock:
                future = manager._futures[child_id]
            assert reached.wait(300), "retry did not reach actual export settlement"
            response = client.post("/jobs/" + child_id + "/cancel", json={"reason": "stop child"})
            assert response.status_code == 200 and response.json()["cancel_requested"]
        finally:
            release.set()
        future.result(timeout=180)
        final = manager._orders.get_run(child_id)
        assert final["status"] == client.get("/jobs/" + child_id).json()["status"] == "canceled"
        assert final[bill_field]["settlement_performed"] and final[bill_field]["charged_seconds"] > 0
        assert "tpe_publication" not in final and "tpe_completion" not in final
        assert client.get("/jobs/" + child_id + "/model").status_code == 409
        assert client.post("/cnn/tpe/jobs/" + child_id + "/retry", json={"idempotency_key": "forbidden"}).status_code == 409
        replay = client.post(retry_url, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == child_id and replay.json()["status"] == "canceled"
        assert manager._orders.get_run_with_order(source_id) == source
        assert _files(manager.jobs_dir / source_id) == source_files
        assert len(manager._orders.list_runs()) == 2
        assert not manager._futures and not manager._cancel_tokens
