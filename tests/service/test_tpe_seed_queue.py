"""Seeded root queue transactions share the established one-dispatch owner."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_queue import (
    prepare_queued_seeded_retry,
    transition_queued_seeded_retry,
    transition_queued_seeded_root,
    transition_queued_tpe_run,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_queue import _StopAt
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_seed_root_execution import registered_root


def pending(tmp_path):
    repository = registered_root(tmp_path)
    run = {**repository.get_run("run"), "status": "pending"}
    repository.upsert_run(run)
    (tmp_path / "run/status.json").write_bytes(_bytes(run))
    return repository


def pending_child(tmp_path, materialize=True):
    """Queue-only fixture; a failed status is NOT a stopped/recoverable proof."""
    repository = pending(tmp_path)
    source = {**repository.get_run("run"), "status": "failed"}
    repository.upsert_run(source)
    (tmp_path / "run/status.json").write_bytes(_bytes(source))
    record = repository.get_run_with_order("run")
    proposal = child(record, "seeded-queue")
    repository.reserve_retry(source=record, initial_run=proposal)
    root = tmp_path / proposal["job_id"]
    if materialize:
        root.mkdir()
        (root / "order.json").write_bytes(_bytes(record["order"]))
        (root / "status.json").write_bytes(_bytes(proposal))
    return repository, root


@pytest.mark.parametrize("point", [None, "seeded_workspace_after_order.json", "seeded_workspace_after_status.json"])
def test_prepare_registered_child_and_replay_before_queue(tmp_path, point):
    repository, root = pending_child(tmp_path, materialize=False)
    before = repository.get_run(root.name)
    source_files = _files(tmp_path / "run")
    if point:
        with pytest.raises(CancellationRequested):
            prepare_queued_seeded_retry(repository, tmp_path, root.name, cancellation_token=_StopAt(point))
        assert repository.get_run(root.name) == before
    prepared = prepare_queued_seeded_retry(repository, tmp_path, root.name)
    assert not prepared["dispatch_authorized"] and prepared["reused"] == bool(point)
    files = _files(root)
    assert prepare_queued_seeded_retry(repository, tmp_path, root.name)["reused"]
    assert _files(root) == files and repository.get_run(root.name) == before
    assert _files(tmp_path / "run") == source_files
    started = transition_queued_seeded_retry(repository, tmp_path, root.name, start=True)
    assert started["dispatch_authorized"] and started["run"]["status"] == "running"
    with pytest.raises(ValueError):
        prepare_queued_seeded_retry(repository, tmp_path, root.name)


@pytest.mark.parametrize("fault", ["unknown_directory", "status", "order", "authority", "extra_file"])
def test_workspace_preparation_refuses_overwrite(tmp_path, fault):
    repository, root = pending_child(tmp_path, materialize=False)
    if fault == "unknown_directory":
        root.mkdir()
    else:
        prepare_queued_seeded_retry(repository, tmp_path, root.name)
        if fault == "authority":
            repository.upsert_run({**repository.get_run("run"), "note": "changed"})
        else:
            name = "unexpected.txt" if fault == "extra_file" else fault + ".json"
            (root / name).write_text("{}")
    files, before = _files(root), repository.get_run(root.name)
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare_queued_seeded_retry(repository, tmp_path, root.name)
    assert _files(root) == files and repository.get_run(root.name) == before


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("point", [None, "tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_child_queue_start_cancel_and_replay(tmp_path, start, point):
    repository, root = pending_child(tmp_path)
    source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
    reason = "" if start else "queued child cancellation"
    if point:
        with pytest.raises(CancellationRequested):
            transition_queued_seeded_retry(repository, tmp_path, root.name, start=start, reason=reason,
                                           cancellation_token=_StopAt(point))
        assert repository.get_run(root.name)["status"] == (
            "pending" if point == "tpe_queue_before_commit" else "running" if start else "canceled")
    result = transition_queued_seeded_retry(repository, tmp_path, root.name, start=start, reason=reason)
    assert result["run"]["status"] == ("running" if start else "canceled")
    assert result["dispatch_authorized"] == (start and point != "tpe_queue_before_status_replace")
    assert (root / "status.json").read_bytes() == _bytes(result["run"])
    after = _files(root)
    assert transition_queued_seeded_retry(repository, tmp_path, root.name, start=start, reason=reason) == {
        "run": result["run"], "dispatch_authorized": False, "reused": True}
    assert _files(root) == after
    assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files


@pytest.mark.parametrize("fault", ["root", "source_running", "source_delivery", "cross_root", "source_changed"])
def test_child_queue_rejects_invalid_ancestry_without_writes(tmp_path, fault):
    repository, root = pending_child(tmp_path)
    run_id = root.name
    if fault == "root":
        run_id = "run"
        repository.upsert_run({**repository.get_run("run"), "status": "pending"})
    elif fault == "source_running":
        repository.upsert_run({**repository.get_run("run"), "status": "running"})
    elif fault == "source_delivery":
        # Protected settlement fields can only be written by an owning
        # transaction; ordinary upsert deliberately strips forged additions.
        with repository._connect() as connection:
            repository._upsert_run(connection, {**repository.get_run("run"), "tpe_seed_root_delivery": {}})
    elif fault == "cross_root":
        repository.upsert_run({**repository.get_run(root.name), "root_job_id": "other"})
    else:
        transition_queued_seeded_retry(repository, tmp_path, run_id, start=True)
        repository.upsert_run({**repository.get_run("run"), "maintenance_note": "changed after queue commit"})
    before, files = repository.get_run(run_id), _files(tmp_path)
    with pytest.raises(ValueError):
        transition_queued_seeded_retry(repository, tmp_path, run_id, start=True)
    assert repository.get_run(run_id) == before and _files(tmp_path) == files


@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("point", [None, "tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_start_cancel_and_interrupted_replication(tmp_path, start, point):
    repository = pending(tmp_path)
    reason = "" if start else "queued cancellation"
    if point:
        with pytest.raises(CancellationRequested):
            transition_queued_seeded_root(repository, tmp_path, "run", start=start, reason=reason,
                                          cancellation_token=_StopAt(point))
        assert repository.get_run("run")["status"] == (
            "pending" if point == "tpe_queue_before_commit" else "running" if start else "canceled")
    result = transition_queued_seeded_root(repository, tmp_path, "run", start=start, reason=reason)
    assert result["run"]["status"] == ("running" if start else "canceled")
    assert result["dispatch_authorized"] == (start and point != "tpe_queue_before_status_replace")
    assert (tmp_path / "run/status.json").read_bytes() == _bytes(result["run"])
    files = _files(tmp_path / "run")
    assert transition_queued_seeded_root(repository, tmp_path, "run", start=start, reason=reason) == {
        "run": result["run"], "dispatch_authorized": False, "reused": True}
    with pytest.raises(ValueError):
        transition_queued_seeded_root(repository, tmp_path, "run", start=not start)
    assert _files(tmp_path / "run") == files


@pytest.mark.parametrize("fault", ["status", "order", "seeded_artifact", "contract"])
def test_rejects_stale_or_used_root_without_writes(tmp_path, fault):
    repository = pending(tmp_path)
    root = tmp_path / "run"
    if fault in {"status", "order"}:
        (root / (fault + ".json")).write_text("{}")
    elif fault == "seeded_artifact":
        (root / "seeded-tpe-root-source.json").write_text("{}")
    before, files = repository.get_run("run"), _files(root)
    call = transition_queued_tpe_run if fault == "contract" else transition_queued_seeded_root
    with pytest.raises(ValueError):
        call(repository, tmp_path, "run", start=True)
    assert repository.get_run("run") == before and _files(root) == files


def test_seeded_retry_cannot_enter_root_queue(tmp_path):
    repository = pending(tmp_path)
    source = {**repository.get_run("run"), "status": "failed"}
    repository.upsert_run(source)
    record = repository.get_run_with_order("run")
    proposal = child(record, "queue-rejection")
    repository.reserve_retry(source=record, initial_run=proposal)
    before = repository.get_run(proposal["job_id"])
    with pytest.raises(ValueError, match="root Run"):
        transition_queued_seeded_root(repository, tmp_path, proposal["job_id"], start=True)
    assert repository.get_run(proposal["job_id"]) == before
    assert repository.get_run_with_order("run") == record
    assert not (tmp_path / proposal["job_id"]).exists()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU lifecycle")
def test_real_seeded_queue_start_completes_root_lifecycle(tmp_path, monkeypatch):
    from dsnnml.service.tpe_seed_root_lifecycle import execute_seeded_root_lifecycle
    from tests.service import test_tpe_seed_root_execution as fixtures

    original = fixtures.order_fixture
    def order(path):
        value = original(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        return value
    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = pending(tmp_path)
    started = transition_queued_seeded_root(repository, tmp_path, "run", start=True)
    assert started["dispatch_authorized"]
    final, reused = execute_seeded_root_lifecycle(repository, tmp_path, "run")
    assert final["status"] == "succeeded" and not reused
    assert final["started_at"] == started["run"]["started_at"]
    files = _files(tmp_path / "run")
    with pytest.raises(ValueError):
        transition_queued_seeded_root(repository, tmp_path, "run", start=True)
    assert repository.get_run("run") == final and _files(tmp_path / "run") == files


@pytest.mark.parametrize("length", [210, 250])
@pytest.mark.parametrize("start", [True, False])
@pytest.mark.parametrize("point", [None, "tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_long_queue_replica_preserves_single_dispatch(tmp_path, length, start, point):
    """Real queue transactions and file replication, no recovery approval or training."""
    from dsnnml._paths import io_path

    repository, short_root = pending_child(tmp_path, materialize=False)
    jobs = tmp_path / ("x" * max(1, length - len(str(tmp_path)) - 1))
    io_path(jobs).mkdir()
    root = jobs / short_root.name
    source = repository.get_run_with_order("run"), _files(tmp_path / "run")
    prepared = prepare_queued_seeded_retry(repository, jobs, root.name)
    assert not prepared["dispatch_authorized"] and not prepared["reused"]
    assert prepare_queued_seeded_retry(repository, jobs, root.name)["reused"]
    reason = "" if start else "cancel before work"
    if point:
        with pytest.raises(CancellationRequested):
            transition_queued_seeded_retry(repository, jobs, root.name, start=start, reason=reason,
                                           cancellation_token=_StopAt(point))
        assert repository.get_run(root.name)["status"] == (
            "pending" if point == "tpe_queue_before_commit" else "running" if start else "canceled")
    result = transition_queued_seeded_retry(repository, jobs, root.name, start=start, reason=reason)
    assert result["dispatch_authorized"] == (start and point != "tpe_queue_before_status_replace")
    assert io_path(root / "status.json").read_bytes() == _bytes(result["run"])
    assert not io_path(root / "queue-status.pending.json").exists()
    files = _files(root)
    assert transition_queued_seeded_retry(repository, jobs, root.name, start=start, reason=reason) == {
        "run": result["run"], "dispatch_authorized": False, "reused": True}
    assert _files(root) == files
    io_path(root / "status.json").write_bytes(b"changed replica")
    with pytest.raises(ValueError, match="replica changed"):
        transition_queued_seeded_retry(repository, jobs, root.name, start=start, reason=reason)
    assert io_path(root / "status.json").read_bytes() == b"changed replica"
    assert repository.get_run(root.name) == result["run"]
    assert (repository.get_run_with_order("run"), _files(tmp_path / "run")) == source
