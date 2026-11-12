"""Tiny CPU Joint whole-Run isolation; faults only stop test-owned processes."""

import json
import os
import sqlite3
import time
from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service import test_joint_candidate_restart as restart_tests
from tests.service.test_joint_candidate_admission import register
from tests.service.test_joint_candidate_assessment import real_parent
from tests.service.test_joint_candidate_execution import setup
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.service.test_service import _process_cooperative_runner, _process_tree_runner, _wait_path


@pytest.fixture(scope="module")
def process_case(tmp_path_factory, joint_case):  # noqa: F811
    root = tmp_path_factory.mktemp("joint-process")
    app = create_app(jobs_dir=root / "jobs", execution_mode="process", run_timeout_seconds=45)
    with TestClient(app) as client:
        manager = app.state.manager
        parent, recipe, ref = setup(manager.jobs_dir, joint_case[2])
        real_parent(parent, recipe, joint_case[1])
        order = json.loads(manager.order_path("parent").read_text(encoding="utf-8"))
        order["order_id"] = "parent-order"
        register(manager, "parent", order, "succeeded")
        yield client, manager, dict(artifact=ref.to_dict(), reason="process isolation", epochs=2,
            batch_size=7, device="cpu")


def submit(case, key):
    client, manager, body = case
    response = client.post("/jobs/parent/candidates", json={**body, "idempotency_key": key})
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def test_real_nested_spawn_candidate_and_direct_epoch_retry(process_case, monkeypatch):
    client, manager, _ = process_case
    before = file_bytes(manager._job_dir("parent"))
    calls = []
    apply = manager._apply_acceptance
    def fail(**kwargs):
        calls.append(os.getpid())
        raise RuntimeError("controlled owner acceptance failure")
    with monkeypatch.context() as patch:
        patch.setattr(manager, "_apply_acceptance", fail)
        source = submit(process_case, "process-retry")
        failed = terminal(manager, source)
    assert failed["status"] == "failed" and "owner acceptance" in failed["error"]
    assert failed["execution_mode"] == "process" and calls == [os.getpid()]
    source_before = file_bytes(manager._job_dir(source))
    response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "restore"})
    assert response.status_code == 202, response.text
    done = terminal(manager, response.json()["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    assert manager._apply_acceptance == apply
    assert done["summary"]["resumed_from_epoch"] == 2 and done["summary"]["resume_source_job_id"] == source
    assert done["source_job_id"] == source and done["attempt"] == 2
    stage, = StageManifestStore(manager._job_dir(done["job_id"]) / "stages").list()
    assert stage["execution_runtime"]["executor"] == "node_process" and stage["cache_reusable"] is False
    assert client.get(f'/jobs/{done["job_id"]}/model').status_code == 200
    assert file_bytes(manager._job_dir("parent")) == before
    assert file_bytes(manager._job_dir(source)) == source_before


def test_real_process_restart_and_restart_retry(process_case, monkeypatch):
    client, manager, body = process_case
    def fail(*a, **k):
        raise RuntimeError("controlled dispatch failure")
    with monkeypatch.context() as patch:
        patch.setattr(manager._pool, "submit", fail)
        response = client.post("/jobs/parent/candidates", json={**body, "idempotency_key": "before-epoch"})
    assert response.status_code == 409
    source = next(run["job_id"] for run in manager._orders.list_runs()
        if "controlled dispatch failure" in (run.get("error") or ""))
    case = client, manager, source, dict(mode="from_parent", reason="显式重启", idempotency_key="restart-one")
    restart_tests.test_explicit_restart_new_order_default_spawn_and_replay(case, monkeypatch)
    restart_tests.test_restart_own_epoch_retry_preserves_origin_and_original_replay(case, monkeypatch)


@pytest.mark.parametrize("when", ["before_child", "after_child"])
def test_authority_change_across_process_boundary_is_rejected(process_case, monkeypatch, when):
    client, manager, _ = process_case
    parent = deepcopy(manager.get("parent"))
    invoke = manager._invoke_isolated_runner
    def changed(ctx, **kwargs):
        if when == "before_child":
            manager._persist({**parent, "status": "failed"})
        result = invoke(ctx, **kwargs)
        if when == "after_child":
            manager._persist({**parent, "status": "failed"})
        return result
    monkeypatch.setattr(manager, "_invoke_isolated_runner", changed)
    try:
        job = submit(process_case, when)
        failed = terminal(manager, job)
        assert failed["status"] == "failed", failed
        if when == "before_child":
            assert "IsolatedRunnerError" in failed["error"]
            assert not list((manager._job_dir(job) / "stages").glob("*.json"))
        assert client.get(f"/jobs/{job}/model").status_code == 409
    finally:
        manager._persist(parent)


class _ControlledRunner(DefaultJobRunner):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def _run_joint_candidate_order(self, ctx):
        ctx.job_dir.joinpath("child-pid").write_text(str(os.getpid()), encoding="utf-8")
        if self.mode == "cooperative":
            return _process_cooperative_runner(ctx)
        if self.mode == "cancel_error":
            ctx.job_dir.joinpath("process-started").write_text("ready", encoding="utf-8")
            while not ctx.cancellation_token.is_requested:
                time.sleep(0.005)
            raise ValueError("controlled authority error racing cancellation")
        return _process_tree_runner(ctx)


@pytest.mark.parametrize("mode", ["cooperative", "cancel_error", "forced", "timeout"])
def test_process_cancel_timeout_and_tree_quarantine(process_case, monkeypatch, mode):
    client, manager, _ = process_case
    monkeypatch.setattr(manager, "_runner", _ControlledRunner(mode))
    cooperative = mode in {"cooperative", "cancel_error"}
    monkeypatch.setattr(manager, "_cancel_grace_seconds", 2 if cooperative else 0.15)
    if mode == "timeout":
        monkeypatch.setattr(manager, "_run_timeout_seconds", 12)
    job = submit(process_case, "stop-" + mode)
    directory = manager._job_dir(job)
    marker = directory / ("process-started" if cooperative else "grandchild-heartbeat")
    _wait_path(marker)
    assert int((directory / "child-pid").read_text(encoding="utf-8")) != os.getpid()
    if mode != "timeout":
        assert client.post(f"/jobs/{job}/cancel", json={"reason": mode}).status_code == 200
    done = terminal(manager, job)
    assert done["status"] == ("failed" if mode == "timeout" else "canceled"), done
    if cooperative:
        assert done["cancel_safe_point"] == ("isolated_cooperative_loop" if mode == "cooperative"
            else "isolated_runner_complete")
    else:
        assert done["process_termination"]["tree_termination_succeeded"] is True
        assert done["artifact_quarantine"]["complete"] is True
        time.sleep(0.2)
        stopped = marker.read_bytes()
        time.sleep(0.35)
        assert marker.read_bytes() == stopped
    assert client.get(f"/jobs/{job}/model").status_code == 409
    assert client.get(f"/jobs/{job}/card").status_code == 409


def test_readonly_repository_observes_live_commits_without_schema_or_write(process_case, monkeypatch):
    _, manager, _ = process_case
    parent = deepcopy(manager.get("parent"))
    reader = ReadOnlyRunRepository(manager._orders.db_path)
    monkeypatch.setattr(ProductionOrderRepository, "_initialize_schema", lambda *a: pytest.fail("child initialized DB"))
    assert reader.get_run_with_order("parent")["run"] == parent
    try:
        manager._persist({**parent, "status": "failed"})
        assert reader.get_run_with_order("parent")["run"]["status"] == "failed"
    finally:
        manager._persist(parent)
    def write(connection, job_id):
        connection.execute("DELETE FROM training_runs WHERE job_id = ?", (job_id,))
    monkeypatch.setattr(ProductionOrderRepository, "_run_with_order", staticmethod(write))
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        reader.get_run_with_order("parent")
    assert manager.get("parent") == parent


def test_readonly_missing_database_is_not_created(tmp_path):
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(sqlite3.OperationalError):
        ReadOnlyRunRepository(path).get_run_with_order("parent")
    assert not path.exists()
