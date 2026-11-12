"""Unused-attempt closure races only against a serialized first worker start."""

import pytest

from dsnnml.service.tpe_cancellation import request_tpe_cancellation
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_lifecycle import execute_tpe_lifecycle
from dsnnml.service.tpe_unstarted import close_unstarted_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_root_dispatch import _setup
from tests.service.test_tpe_root_start_authority import _owner


@pytest.mark.parametrize("kind", ["root", "training", "recovery"])
@pytest.mark.parametrize("canceled", [False, True])
def test_unstarted_close_prevents_late_arm_and_preserves_source(tmp_path, kind, canceled):
    source = source_files = None
    if kind == "root":
        repo, root = _setup(tmp_path)
        owner = _owner(repo, root)
    else:
        from dsnnml.service.tpe_delivery_preparation_supervision import (
            TPEDeliveryPreparationStopRecorder,
        )
        from dsnnml.service.tpe_retry_preparation_supervision import TPERetryPreparationStopRecorder
        from tests.service.test_tpe_delivery_preparation_supervision import setup

        repo, order, request, root = setup(tmp_path, "verification")
        (root / "order.json").write_bytes(_bytes(order))
        (root / "status.json").write_bytes(_bytes(repo.get_run(root.name)))
        cls = TPERetryPreparationStopRecorder if kind == "training" else TPEDeliveryPreparationStopRecorder
        owner = cls(repo, request, order, stage="verification")
        source = repo.get_run_with_order("run")
        source_files = _files(tmp_path / "run")
    final, reused = close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="retire unused attempt")
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    files = _files(root)
    with pytest.raises(ValueError):
        owner.arm()
    assert not owner.armed and _files(root) == files
    assert close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="retire unused attempt") == (final, True)
    assert _files(root) == files
    if source is not None:
        assert repo.get_run_with_order("run") == source and _files(tmp_path / "run") == source_files


@pytest.mark.parametrize("fault", ["armed", "late_intent", "status", "delivery"])
def test_unstarted_close_cannot_cover_started_or_changed_evidence(tmp_path, monkeypatch, fault):
    repo, root = _setup(tmp_path)
    if fault == "armed":
        _owner(repo, root).arm()
    elif fault == "late_intent":
        original = repo._assert_authority

        def race(connection, records):
            original(connection, records)
            (root / "tpe-supervision-start.json").write_text("{}")

        monkeypatch.setattr(repo, "_assert_authority", race)
    elif fault == "status":
        (root / "status.json").write_text("{}")
    else:
        (root / "card.json").write_text("{}")
    before = repo.get_run(root.name)
    with pytest.raises(ValueError):
        close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=True, reason="cannot erase ownership")
    assert repo.get_run(root.name) == before


def test_durable_cancel_before_first_worker_closes_without_training(tmp_path):
    repo, root = _setup(tmp_path)
    request_tpe_cancellation(repo, tmp_path, root.name, reason="stop before dispatch")
    final = execute_tpe_lifecycle(repo, tmp_path, root.name)
    assert final["status"] == "canceled"
    assert not any(path.name.startswith("tpe") for path in root.iterdir())


@pytest.mark.parametrize("canceled", [False, True])
def test_committed_queue_start_can_be_retired_without_redispatch(tmp_path, canceled):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.tpe_queue import transition_queued_tpe_run
    from tests.service.test_tpe_queue import _pending, _StopAt

    repo, root = _pending(tmp_path)
    with pytest.raises(CancellationRequested):
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True,
            cancellation_token=_StopAt("tpe_queue_before_status_replace"))
    repaired = transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
    assert repaired["reused"] and not repaired["dispatch_authorized"]
    owner = _owner(repo, root)
    queue_receipt = (root / "queue-transition.json").read_bytes()
    final, reused = close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="owner restart")
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    with pytest.raises(ValueError):
        owner.arm()
    assert not owner.armed and (root / "queue-transition.json").read_bytes() == queue_receipt
