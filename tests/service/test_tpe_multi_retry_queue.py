"""Vector queue ownership fixtures, explicitly not numerical recovery approval."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_queue import (
    prepare_queued_multi_retry,
    transition_queued_multi_retry,
    transition_queued_multi_root,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_queue import _StopAt
from tests.service.test_tpe_retry_registration import child


def pending_child(tmp_path, *, generation=2, materialize=True):
    repo, _, source = _source(tmp_path)
    for attempt in range(2, generation + 1):
        proposal = child(source, "multi-queue-" + str(attempt))
        repo.reserve_retry(source=source, initial_run=proposal)
        root = tmp_path / proposal["job_id"]
        if attempt < generation:
            source = _status(repo, root, proposal, "failed")
    if materialize:
        prepare_queued_multi_retry(repo, tmp_path, root.name)
    return repo, root


@pytest.mark.parametrize("generation", [2, 3])
@pytest.mark.parametrize("point", [None, "multi_workspace_after_order.json", "multi_workspace_after_status.json"])
def test_prepare_vector_child_replays_only_exact_partial_workspace(tmp_path, generation, point):
    repo, root = pending_child(tmp_path, generation=generation, materialize=False)
    before = repo.get_run(root.name)
    if point:
        with pytest.raises(CancellationRequested):
            prepare_queued_multi_retry(repo, tmp_path, root.name, cancellation_token=_StopAt(point))
    prepared = prepare_queued_multi_retry(repo, tmp_path, root.name)
    assert not prepared["dispatch_authorized"] and prepared["reused"] == bool(point)
    files = _files(root)
    assert prepare_queued_multi_retry(repo, tmp_path, root.name)["reused"]
    assert _files(root) == files and repo.get_run(root.name) == before


@pytest.mark.parametrize("generation", [2, 3])
@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("point", [None, "tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_vector_queue_has_one_dispatch_and_no_replay_permission(tmp_path, generation, start, point):
    repo, root = pending_child(tmp_path, generation=generation)
    ancestors = [item for item in repo.list_runs() if item["job_id"] != root.name]
    reason = "" if start else "queued cancel"
    if point:
        with pytest.raises(CancellationRequested):
            transition_queued_multi_retry(repo, tmp_path, root.name, start=start, reason=reason,
                                          cancellation_token=_StopAt(point))
    result = transition_queued_multi_retry(repo, tmp_path, root.name, start=start, reason=reason)
    assert result["dispatch_authorized"] == (start and point != "tpe_queue_before_status_replace")
    assert result["run"]["status"] == ("running" if start else "canceled")
    files = _files(root)
    replay = transition_queued_multi_retry(repo, tmp_path, root.name, start=start, reason=reason)
    assert replay["reused"] and not replay["dispatch_authorized"] and replay["run"] == result["run"]
    with pytest.raises(ValueError):
        transition_queued_multi_retry(repo, tmp_path, root.name, start=not start)
    with pytest.raises(ValueError):
        transition_queued_multi_root(repo, tmp_path, root.name, start=start, reason=reason)
    assert _files(root) == files
    assert [item for item in repo.list_runs() if item["job_id"] != root.name] == ancestors


@pytest.mark.parametrize("fault", ["root", "parent", "workspace", "order", "status", "used"])
def test_vector_queue_refuses_changed_authority_or_workspace(tmp_path, fault):
    repo, root = pending_child(tmp_path, generation=3)
    if fault in {"root", "parent"}:
        key = "run" if fault == "root" else repo.get_run(root.name)["source_job_id"]
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(key), "unexpected": True})
    elif fault == "workspace":
        (root / "queue-workspace.json").write_bytes(b"{}")
    else:
        (root / {"order": "order.json", "status": "status.json", "used": "tpe-owner.json"}[fault]).write_bytes(b"{}")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        prepare_queued_multi_retry(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files


def test_changed_root_cannot_repair_already_committed_descendant_queue(tmp_path):
    repo, root = pending_child(tmp_path, generation=3)
    with pytest.raises(CancellationRequested):
        transition_queued_multi_retry(repo, tmp_path, root.name, start=True,
                                      cancellation_token=_StopAt("tpe_queue_before_status_replace"))
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run("run"), "changed": True})
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        transition_queued_multi_retry(repo, tmp_path, root.name, start=True)
    assert repo.get_run(root.name) == before and _files(root) == files
    assert (root / "status.json").read_bytes() != _bytes(before)


@pytest.mark.parametrize("ancestor", ["root", "parent"])
@pytest.mark.parametrize("start", [False, True])
def test_prepared_vector_queue_cannot_adopt_changed_ancestor_before_first_start(tmp_path, ancestor, start):
    repo, root = pending_child(tmp_path, generation=3)
    key = "run" if ancestor == "root" else repo.get_run(root.name)["source_job_id"]
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(key), "changed_after_workspace_preparation": True})
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        transition_queued_multi_retry(repo, tmp_path, root.name, start=start)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("phase", ["fresh", "uncommitted", "committed", "replicated"])
@pytest.mark.parametrize("fault", ["missing", "invalid", "authority", "order", "run", "bytes"])
def test_vector_queue_requires_exact_preparation_receipt_on_start_and_replay(tmp_path, phase, fault):
    from dsnnml.service.tpe_attempt_evidence import _decode

    repo, root = pending_child(tmp_path, generation=3)
    if phase in {"uncommitted", "committed"}:
        point = "tpe_queue_before_commit" if phase == "uncommitted" else "tpe_queue_before_status_replace"
        with pytest.raises(CancellationRequested):
            transition_queued_multi_retry(repo, tmp_path, root.name, start=True, cancellation_token=_StopAt(point))
    elif phase == "replicated":
        transition_queued_multi_retry(repo, tmp_path, root.name, start=True)
    receipt = root / "queue-workspace.json"
    original = receipt.read_bytes()
    if fault == "missing":
        receipt.unlink()
    elif fault == "invalid":
        receipt.write_bytes(b"{}")
    elif fault == "bytes":
        receipt.write_bytes(original + b"\n")
    else:
        value = _decode(original)
        value[{"authority": "authority_sha256", "order": "order_sha256", "run": "pending_run_sha256"}[fault]] = "0" * 64
        receipt.write_bytes(_bytes(value))
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        transition_queued_multi_retry(repo, tmp_path, root.name, start=True)
    assert repo.get_run(root.name) == before and _files(root) == files
    receipt.write_bytes(original)
    result = transition_queued_multi_retry(repo, tmp_path, root.name, start=True)
    assert result["dispatch_authorized"] == (phase in {"fresh", "uncommitted"})


@pytest.mark.parametrize("point", ["tpe_queue_before_commit", "tpe_queue_before_status_replace"])
def test_vector_preparation_change_during_transition_does_not_authorize_dispatch(tmp_path, point):
    repo, root = pending_child(tmp_path)
    original = (root / "queue-workspace.json").read_bytes()

    class ChangeAt:
        def raise_if_requested(self, current):
            if current == point:
                (root / "queue-workspace.json").write_bytes(b"{}")

    with pytest.raises(ValueError):
        transition_queued_multi_retry(repo, tmp_path, root.name, start=True, cancellation_token=ChangeAt())
    assert repo.get_run(root.name)["status"] == ("pending" if point == "tpe_queue_before_commit" else "running")
    assert not list(root.glob("tpe*"))
    (root / "queue-workspace.json").write_bytes(original)
    result = transition_queued_multi_retry(repo, tmp_path, root.name, start=True)
    assert result["dispatch_authorized"] == (point == "tpe_queue_before_commit")
