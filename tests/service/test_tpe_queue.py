"""Pending start/cancel ownership and restartable status replication."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from dsnnml.service.tpe_queue import transition_queued_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


def _pending(tmp_path):
    repo, root = _setup(tmp_path)
    run = {**repo.get_run(root.name), "status": "pending"}
    repo.upsert_run(run)
    (root / "status.json").write_bytes(_bytes(run))
    return repo, root


class _StopAt(CancellationToken):
    def __init__(self, point):
        super().__init__()
        self.point = point

    def raise_if_requested(self, safe_point=""):
        if safe_point == self.point:
            raise CancellationRequested("test transition interruption", safe_point)


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("point", [None, "tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_queue_transition_replay_never_grants_second_dispatch(tmp_path, start, point):
    repo, root = _pending(tmp_path)
    reason = "" if start else "queued cancel"
    if point:
        with pytest.raises(CancellationRequested):
            transition_queued_tpe_run(repo, tmp_path, root.name, start=start, reason=reason,
                                      cancellation_token=_StopAt(point))
        assert repo.get_run(root.name)["status"] == ("pending" if point == "tpe_queue_before_commit" else "running" if start else "canceled")
    result = transition_queued_tpe_run(repo, tmp_path, root.name, start=start, reason=reason)
    assert result["run"]["status"] == ("running" if start else "canceled")
    assert result["dispatch_authorized"] == (start and point != "tpe_queue_before_status_replace")
    assert result["reused"] == (point == "tpe_queue_before_status_replace")
    assert (root / "status.json").read_bytes() == _bytes(result["run"])
    files = _files(root)
    replay = transition_queued_tpe_run(repo, tmp_path, root.name, start=start, reason=reason)
    assert replay == {"run": result["run"], "dispatch_authorized": False, "reused": True}
    with pytest.raises(ValueError):
        transition_queued_tpe_run(repo, tmp_path, root.name, start=not start)
    assert _files(root) == files and repo.get_run(root.name) == result["run"]
    assert not (root / "tpe").exists()


@pytest.mark.parametrize("fault", ["status", "order", "used", "authority", "pending_replica"])
def test_queue_transition_refuses_inconsistent_evidence(tmp_path, monkeypatch, fault):
    repo, root = _pending(tmp_path)
    if fault == "pending_replica":
        with pytest.raises(CancellationRequested):
            transition_queued_tpe_run(repo, tmp_path, root.name, start=True,
                                      cancellation_token=_StopAt("tpe_queue_before_status_replace"))
        (root / "queue-status.pending.json").write_text("{}")
    elif fault in {"status", "order"}:
        (root / (fault + ".json")).write_text("{}")
    elif fault == "used":
        (root / "tpe-supervision-start.json").write_text("{}")
    else:
        original = repo._assert_authority

        def changed(connection, records):
            original(connection, records)
            raise ValueError("authority changed")

        monkeypatch.setattr(repo, "_assert_authority", changed)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_queue_start_runs_through_lifecycle(tmp_path):
    repo, root = _pending(tmp_path)
    started = transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
    assert started["dispatch_authorized"]
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "succeeded"
    files = _files(root)
    with pytest.raises(ValueError):
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
    assert repo.get_run(root.name) == final and _files(root) == files


@pytest.mark.parametrize("start,reason", [(1, ""), (True, "unexpected reason"), (False, None), (False, "x" * 1025)])
def test_invalid_queue_request_never_writes(tmp_path, start, reason):
    repo, root = _pending(tmp_path)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        transition_queued_tpe_run(repo, tmp_path, root.name, start=start, reason=reason)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("start", [True, False])
def test_registered_retry_queue_preserves_source_without_claiming_training(tmp_path, start):
    repo, source_root = _pending(tmp_path)
    source_run = {**repo.get_run(source_root.name), "status": "failed"}
    repo.upsert_run(source_run)
    (source_root / "status.json").write_bytes(_bytes(source_run))
    source = repo.get_run_with_order(source_root.name)
    proposal = child(source, "queue-only")
    repo.reserve_retry(source=source, initial_run=proposal)
    root = tmp_path / proposal["job_id"]
    root.mkdir()
    (root / "order.json").write_bytes(_bytes(source["order"]))
    (root / "status.json").write_bytes(_bytes(repo.get_run(root.name)))
    source_files = _files(source_root)
    result = transition_queued_tpe_run(repo, tmp_path, root.name, start=start)
    assert result["run"]["status"] == ("running" if start else "canceled")
    assert result["dispatch_authorized"] is start
    assert not any(k.startswith("tpe_") for k in result["run"])
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
