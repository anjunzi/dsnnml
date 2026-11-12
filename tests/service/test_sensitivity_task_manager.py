import hashlib
from threading import Event

import pytest

from dsnnml.service import sensitivity_task_manager as module
from tests.inference.test_sensitivity import options, registered, request  # noqa: F401
from tests.service.test_sensitivity_source import Manager


def setup(tmp_path):
    source = Manager(tmp_path)
    source.jobs_dir = tmp_path
    source.model_path("source").write_bytes((tmp_path / "linear.onnx").read_bytes())
    value = dict(model_sha256=hashlib.sha256(source.model_path("source").read_bytes()).hexdigest(),
                 analysis=request(), selection=options())
    return module.SensitivityTaskManager(source, tmp_path / "analysis"), value


@pytest.mark.usefixtures("registered")
def test_real_worker_success_and_idempotency(tmp_path):
    manager, value = setup(tmp_path)
    try:
        record, replay = manager.submit("source", value, "once")
        other, replay = manager.submit("source", value, "once")
        assert replay and other["task_id"] == record["task_id"]
        manager._futures[record["task_id"]].result(timeout=40)
        result = manager.get(record["task_id"])
        assert result["status"] == "succeeded"
        assert manager.reports.get(result["report_id"])["report"]["metrics"]["mu_star"] == pytest.approx([3, 1], abs=1e-5)
    finally:
        manager.shutdown()


@pytest.mark.usefixtures("registered")
def test_running_cancellation_skips_publication(tmp_path, monkeypatch):
    manager, value = setup(tmp_path)
    ready, release = Event(), Event()
    def blocked(*args, **kwargs):
        ready.set()
        assert release.wait(5)
        kwargs["check_cancelled"]()
        pytest.fail("cancellation ignored")
    monkeypatch.setattr(module, "evaluate_source", blocked)
    try:
        record, _ = manager.submit("source", value, "cancel")
        assert ready.wait(5)
        assert manager.cancel(record["task_id"])["status"] == "canceling"
        release.set()
        manager._futures[record["task_id"]].result(timeout=10)
        assert manager.get(record["task_id"])["status"] == "canceled"
        assert not manager.reports.root.exists()
    finally:
        release.set()
        manager.shutdown()


@pytest.mark.usefixtures("registered")
def test_owner_lock_and_abandoned_state_reopen(tmp_path):
    manager, value = setup(tmp_path)
    source = manager.sources
    try:
        with pytest.raises(OSError):
            module.SensitivityTaskManager(source, tmp_path / "analysis")
        task, _ = manager.repository.submit(dict(value, source_job_id="source"), "abandoned")
        manager.repository.claim(task["task_id"], "old-owner")
    finally:
        manager.shutdown()
    reopened = module.SensitivityTaskManager(source, tmp_path / "analysis")
    try:
        assert reopened.get(task["task_id"])["error_code"] == "ANALYSIS_INTERRUPTED"
        source.model_path("source").unlink()
        record, replay = reopened.submit("source", value, "abandoned")
        assert replay and record["status"] == "failed"
        assert not reopened._futures
    finally:
        reopened.shutdown()


@pytest.mark.usefixtures("registered")
def test_shutdown_records_failure_without_report(tmp_path, monkeypatch):
    manager, value = setup(tmp_path)
    ready = Event()
    def cooperative(*args, **kwargs):
        ready.set()
        for _ in range(500):
            kwargs["check_cancelled"]()
            Event().wait(.01)
        pytest.fail("shutdown did not stop evaluation")
    monkeypatch.setattr(module, "evaluate_source", cooperative)
    try:
        task, _ = manager.submit("source", value, "stop")
        assert ready.wait(5)
    finally:
        manager.shutdown()
    result = manager.get(task["task_id"])
    assert result["status"] == "failed" and result["error_code"] == "ANALYSIS_STOPPED"
    assert not manager.reports.root.exists()
