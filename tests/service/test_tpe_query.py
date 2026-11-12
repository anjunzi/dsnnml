"""HTTP ownership hints must not mutate authoritative execution evidence."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import AuthorityChangedError
from dsnnml.service.tpe_cancellation import request_tpe_cancellation
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_queue import transition_queued_tpe_run
from dsnnml.service.tpe_unstarted import close_unstarted_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_manager import _attach
from tests.service.test_tpe_queue import _pending as _minimal_pending


def _pending(tmp_path):
    repo, root = _minimal_pending(tmp_path)
    run = {**repo.get_run(root.name), "submitted_at": "2026-10-14T08:00:00+08:00"}
    repo.upsert_run(run)
    (root / "status.json").write_bytes(_bytes(run))
    return repo, root


@pytest.mark.parametrize("state", ["absent", "recorded", "unreadable", "ownerless", "done"])
def test_query_observes_without_mutating_run_files_or_token(tmp_path, state):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        repo, root = _pending(tmp_path)
        _attach(manager, repo, root)
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
        if state == "recorded":
            request_tpe_cancellation(repo, tmp_path, root.name, reason="stop")
        elif state == "unreadable":
            (root / "cancel-request.json").write_text("{}")
        elif state == "ownerless":
            manager._futures.pop(root.name)
        elif state == "done":
            manager._futures[root.name].set_result(None)
        before, files = repo.get_run(root.name), _files(root)
        token = manager._cancel_tokens[root.name]
        detail = client.get("/jobs/" + root.name)
        assert detail.status_code == 200
        value = detail.json()["runtime_observation"]
        assert value["scope"] == "local_tpe_owner"
        assert value["observed_status"] == detail.json()["status"] == "running"
        assert value["owner_active"] == (state not in ("ownerless", "done"))
        assert value["cancel_requested"] == (None if state == "unreadable" else state == "recorded")
        assert value["coordination_required"] == (state in ("ownerless", "done", "unreadable"))
        assert client.get("/jobs").json()["jobs"][0]["runtime_observation"] == value
        assert repo.get_run(root.name) == manager.get(root.name) == before
        assert _files(root) == files and not token.is_requested


def test_cancel_http_exposes_intent_not_terminal_state(tmp_path):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        repo, root = _pending(tmp_path)
        _attach(app.state.manager, repo, root)
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
        before = repo.get_run(root.name)
        response = client.post("/jobs/" + root.name + "/cancel", json={"reason": "operator stop"})
        assert response.status_code == 200
        assert response.json()["cancel_requested"] is True
        assert response.json()["status"] == "running"
        assert repo.get_run(root.name) == before


@pytest.mark.parametrize("raced", [False, True])
def test_cancel_terminal_race_returns_409_without_request(tmp_path, monkeypatch, raced):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        repo, root = _pending(tmp_path)
        _attach(app.state.manager, repo, root)
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)

        def commit_terminal(*args, **kwargs):
            close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=False, reason="stopped before start")

        if raced:
            def request(*args, **kwargs):
                commit_terminal()
                raise AuthorityChangedError("terminal commit won")
            monkeypatch.setattr("dsnnml.service.tpe_manager.request_tpe_cancellation", request)
        else:
            commit_terminal()
        response = client.post("/jobs/" + root.name + "/cancel", json={})
        assert response.status_code == 409
        assert "JOB_NOT_CANCELABLE" in response.text
        assert repo.get_run(root.name)["status"] == "failed"
        assert not (root / "cancel-request.json").exists()
        assert not app.state.manager._cancel_tokens[root.name].is_requested


def test_observation_schema_describes_non_authoritative_scope(tmp_path):
    app = create_app(jobs_dir=tmp_path)
    try:
        schema = app.openapi()["components"]["schemas"]
        assert "runtime_observation" in schema["JobInfo"]["properties"]
        assert "不代表" in schema["JobCancelRef"]["properties"]["cancel_requested"]["description"]
        assert app.state.manager.runtime_observation("missing") is None
    finally:
        app.state.manager.shutdown()
