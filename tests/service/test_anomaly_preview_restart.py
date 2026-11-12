"""No-training stopped preview restart with real SQLite and owned child proof.

Source training authority is stubbed here; it has separate numerical tests.
"""

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.anomaly_preview_budget import (
    FIELD,
    PREVIEW_GATE_FIELD,
    reconcile_stopped_preview,
    settle_preview_budget,
    transition_preview_start,
)
from dsnnml.service.anomaly_preview_process import run_owned_preview
from dsnnml.service.anomaly_preview_receipt import persist_preview_exit
from dsnnml.service.anomaly_search_isolated_preview import preview_request
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_anomaly_preview_budget import reserve, setup

pytestmark = pytest.mark.skipif(os.name != "nt", reason="real owned Windows preview exit")


@pytest.mark.parametrize("damage", [None, "missing", "request", "tree", "schema", "changed_run"])
def test_restart_requires_bound_exit_and_unchanged_owner(tmp_path, monkeypatch, damage):
    from dsnnml.service import anomaly_search_authority as authority_module
    repo = setup(tmp_path)
    reservation = reserve(repo)
    assert transition_preview_start(repo, reservation, start=True)
    def observe(*args, **kwargs):
        return dict(records=[repo.get_run_with_order("root")], sources={}, recheck=lambda: None)
    monkeypatch.setattr(authority_module, "inspect_anomaly_stopped_sources", observe)
    request = preview_request(tmp_path, "root", observe())
    stopped = run_owned_preview([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                                request=request, timeout=5)
    path = persist_preview_exit(tmp_path, reservation, request, stopped)
    if damage == "missing":
        path.unlink()
    elif damage in {"request", "tree", "schema"}:
        value = json.loads(path.read_text())
        if damage == "request":
            value["request_sha256"] = "a" * 64
        elif damage == "tree":
            value["stopped"]["tree"]["active_processes"] = 1
        else:
            value["schema_version"] = "unknown"
        path.write_text(json.dumps(value))
    elif damage == "changed_run":
        repo.upsert_run({**repo.get_run("root"), "marker": "concurrent change"})
    before = repo.get_run("root")
    manager = JobManager(tmp_path)
    try:
        after = repo.get_run("root")
        if damage is None:
            assert after["status"] == "failed"
            assert after[FIELD]["active"] is None
            assert after[FIELD]["charged_seconds"] == before[FIELD]["charged_seconds"] + stopped["elapsed_seconds"]
            assert after[FIELD]["last"]["outcome"] == "failed"
            assert after[FIELD]["last"]["settlement_reason"] == "restart_stopped_preview"
            assert after[PREVIEW_GATE_FIELD]["state"] == "settled"
        else:
            assert after == before
        manager._recover_orphans()
        assert repo.get_run("root") == after and not manager._futures
    finally:
        manager.shutdown()


def _stopped_case(tmp_path, monkeypatch):
    from dsnnml.service import anomaly_search_authority as authority_module
    repo = setup(tmp_path)
    reservation = reserve(repo)
    assert transition_preview_start(repo, reservation, start=True)
    observed = repo.get_run("root")
    authority = dict(records=[repo.get_run_with_order("root")], sources={}, recheck=lambda: None)
    monkeypatch.setattr(authority_module, "inspect_anomaly_stopped_sources", lambda *a, **k: authority)
    request = preview_request(tmp_path, "root", authority)
    stopped = run_owned_preview([sys.executable, "-c", "import sys; sys.stdin.buffer.read()"],
                                request=request, timeout=5)
    path = persist_preview_exit(tmp_path, reservation, request, stopped)
    return repo, reservation, observed, authority, path


def test_restart_and_original_settlement_have_one_winner(tmp_path, monkeypatch):
    repo, reservation, observed, authority, _ = _stopped_case(tmp_path, monkeypatch)
    barrier = Barrier(2)
    authority["recheck"] = lambda: barrier.wait(timeout=5)
    def restart():
        try:
            return reconcile_stopped_preview(repo, tmp_path, observed)
        except OrderConflictError:
            return False
    def original():
        barrier.wait(timeout=5)
        try:
            settle_preview_budget(repo, reservation, elapsed_seconds=2, outcome="succeeded")
            return True
        except OrderConflictError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.submit(restart), pool.submit(original)
        results = first.result(timeout=10), second.result(timeout=10)
    assert sum(results) == 1
    final = repo.get_run("root")
    assert final[FIELD]["active"] is None
    assert final[FIELD]["last"]["outcome"] == ("failed" if results[0] else "succeeded")
    with pytest.raises(OrderConflictError):
        settle_preview_budget(repo, reservation, elapsed_seconds=0, outcome="failed")
    assert repo.get_run("root") == final


@pytest.mark.parametrize("change", ["receipt", "run"])
def test_restart_rechecks_after_exit_observation(tmp_path, monkeypatch, change):
    repo, _, observed, authority, path = _stopped_case(tmp_path, monkeypatch)
    def change_after_read():
        if change == "receipt":
            value = json.loads(path.read_text())
            value["stopped"]["elapsed_seconds"] += 1  # Valid shape, different evidence.
            path.write_text(json.dumps(value))
        else:
            repo.upsert_run({**observed, "marker": "new state"})
    authority["recheck"] = change_after_read
    with pytest.raises((ValueError, OrderConflictError)):
        reconcile_stopped_preview(repo, tmp_path, observed)
    expected = observed if change == "receipt" else {**observed, "marker": "new state"}
    assert repo.get_run("root") == expected
