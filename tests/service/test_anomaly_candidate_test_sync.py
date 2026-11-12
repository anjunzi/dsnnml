"""Deterministic test-harness reproduction of success-before-cleanup ordering."""

import threading
from types import SimpleNamespace

from tests.service import test_anomaly_candidate_api as candidates


def test_parent_fixture_waits_for_owner_cleanup_before_hashing(tmp_path, monkeypatch):
    progress = tmp_path / "owned-progress.pt"
    progress.write_bytes(b"temporary successful-parent checkpoint")
    calls = []

    class FinishingOwner:
        def result(self, timeout):
            calls.append(timeout)
            progress.unlink()

    manager = SimpleNamespace(_lock=threading.RLock(), _futures={"parent": FinishingOwner()})
    client = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(manager=manager)),
        post=lambda *a, **k: SimpleNamespace(status_code=202, text="", json=lambda: {"job_id": "parent"}))
    monkeypatch.setattr(candidates, "_dataset", lambda path: None)
    monkeypatch.setattr(candidates, "_request", lambda path: {})
    monkeypatch.setattr(candidates, "_wait", lambda *a: {"status": "succeeded"})
    assert candidates._parent(client, tmp_path) == "parent"
    assert not progress.exists(), "terminal API status precedes owner checkpoint cleanup"
    assert calls == [10]
