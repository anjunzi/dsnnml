"""Orphan finalization must not overwrite a newer Run observation; no training."""

import json

import pytest

from dsnnml.service import anomaly_restart_delivery
from dsnnml.service.job_manager import JobManager
from tests.service.test_anomaly_search_authority import prepared


@pytest.mark.parametrize("status", ["canceling", "succeeded", "running"])
def test_changed_run_survives_orphan_fallback(tmp_path, monkeypatch, status):
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        run = dict(records["root"]["run"], status="running")
        manager._persist(run)
        expected = dict(run, status=status, concurrent_marker="new observation")
        def changed(*args, **kwargs):
            manager._persist(expected)
            raise ValueError("observation changed")
        monkeypatch.setattr(anomaly_restart_delivery, "reconcile_success", changed)
        manager._recover_orphans()
        assert repo.get_run("root") == expected
        assert json.loads(manager._status_path("root").read_text(encoding="utf-8")) == expected
    finally:
        manager.shutdown()


def test_stale_cancel_observation_cannot_quarantine_files(tmp_path, monkeypatch):
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        observed = dict(records["root"]["run"], status="canceling")
        manager._persist(observed)
        current = dict(observed, concurrent_marker="new owner observation")
        manager._persist(current)
        def forbidden(*args, **kwargs):
            raise AssertionError("stale observation must not touch delivery files")
        monkeypatch.setattr(manager, "_quarantine_final_artifacts", forbidden)
        assert not manager._persist_orphan(dict(observed, status="failed"), expected=observed, quarantine=True)
        assert repo.get_run("root") == current
    finally:
        manager.shutdown()
