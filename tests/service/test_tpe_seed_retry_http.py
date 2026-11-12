"""Independent retry gate, request boundaries and real CPU HTTP submission."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app

pytest_plugins = ["tests.service.test_tpe_seed_retry_admission"]

URL = "/cnn/tpe/seeded/jobs/run/retry"
BODY = {"idempotency_key": "http-child", "reason": "continue"}


@pytest.mark.parametrize("value,roots", [(True, False), (1, True), ("true", True)])
def test_retry_configuration_requires_strict_flag_and_roots(tmp_path, value, roots):
    with pytest.raises(ValueError):
        create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path] if roots else [], tpe_seeded_retry_enabled=value)


@pytest.mark.parametrize("enabled", [False, True])
def test_http_gate_replay_conflict_and_request_boundaries(configured, tmp_path, monkeypatch, enabled):
    manager, observations = configured
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=enabled,
                     tpe_seeded_submission_enabled=True, tpe_submission_enabled=True)
    app.state.manager.shutdown()
    app.state.manager = manager
    calls = []
    monkeypatch.setattr("dsnnml.service.tpe_manager.enqueue_registered_seeded_retry",
                        lambda owner, run_id: calls.append(run_id))
    with TestClient(app) as client:
        capabilities = client.get("/capabilities/cnn-tpe-seeded").json()
        assert capabilities["failure_retry_enabled"] is enabled
        assert capabilities["training_submission_enabled"] is True
        for extra in ({"enabled": True}, {"parameters": {}}, {"source_job_id": "another"}, {"attempt": 9}):
            assert client.post(URL, json={**BODY, **extra}).status_code == 422
        response = client.post(URL, json=BODY)
        if not enabled:
            assert response.status_code == 503 and not calls and not observations
            assert len(manager._orders.list_runs()) == 1
            return
        assert response.status_code == 202, response.text
        info = response.json()
        assert info["attempt"] == 2 and not info["idempotent_replay"]
        replay = client.post(URL, json=BODY)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == info["job_id"] and calls == [info["job_id"]]
        assert len(observations) == 1
        assert client.post(URL, json={**BODY, "reason": "changed"}).status_code == 409
        assert client.post("/cnn/tpe/seeded/jobs/missing/retry", json=BODY).status_code == 404
        assert client.post("/cnn/tpe/seeded/jobs/" + info["job_id"] + "/retry", json=BODY).status_code == 409
        assert client.post("/cnn/tpe/jobs/run/retry", json=BODY).status_code == 409


def test_http_queue_failure_replay_does_not_dispatch_again(configured, tmp_path, monkeypatch):
    manager, observations = configured
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    app.state.manager.shutdown()
    app.state.manager = manager
    calls = []

    def reject(*args):
        calls.append(True)
        raise RuntimeError("submit rejected")

    monkeypatch.setattr("dsnnml.service.tpe_manager.enqueue_registered_seeded_retry", reject)
    with TestClient(app) as client:
        assert client.post(URL, json=BODY).status_code == 500
        replay = client.post(URL, json=BODY)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["status"] == "pending" and len(calls) == len(observations) == 1


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU HTTP recovery")
@pytest.mark.parametrize("generations,failure_stage", [(1, "training"), (2, "training"), (2, "preparation")])
def test_real_http_generation_recovery_completes(tmp_path, monkeypatch, generations, failure_stage):
    from dsnnml.service import tpe_seed_root_execution as execution
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    original = fixtures.order_fixture

    def budget(path):
        order = original(path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"].update(max_reserved_epochs=12, timeout_seconds=600)
        return order

    monkeypatch.setattr(fixtures, "order_fixture", budget)
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        repository = fixtures.registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="actual root failed")
        source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
        url = URL
        if generations == 2:
            from tests.service.test_tpe_seed_dispatch import _crash_after_seed_worker
            with monkeypatch.context() as patch:
                if failure_stage == "preparation":
                    def fail(*args, **kwargs):
                        raise OSError("HTTP preparation failure")
                    patch.setattr("dsnnml.service.tpe_seed_preparation.import_seeded_search", fail)
                else:
                    patch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker", _crash_after_seed_worker)
                first = client.post(url, json=BODY)
                assert first.status_code == 202, first.text
                parent = first.json()["job_id"]
                with manager._lock:
                    parent_future = manager._futures[parent]
                parent_future.result(timeout=600)
            assert repository.get_run(parent)["status"] == "failed"
            parent_record, parent_files = repository.get_run_with_order(parent), _files(tmp_path / parent)
            url = "/cnn/tpe/seeded/jobs/" + parent + "/retry"
        response = client.post(url, json=BODY)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        with manager._lock:
            future = manager._futures[child]
        assert response.json()["attempt"] == generations + 1
        replay = client.post(url, json=BODY)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == child
        future.result(timeout=600)
        assert repository.get_run(child)["status"] == "succeeded"
        assert repository.get_run(child)["tpe_seed_completion"]["evidence"]["reserved_epochs"] == (
            10 if failure_stage == "preparation" else 9)
        replay = client.post(url, json=BODY)
        assert replay.status_code == 202 and replay.json()["status"] == "succeeded"
        assert replay.json()["idempotent_replay"] and not manager._futures
        assert len(repository.list_runs()) == generations + 1
        if generations == 2:
            assert repository.get_run_with_order(parent) == parent_record and _files(tmp_path / parent) == parent_files
        assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files
