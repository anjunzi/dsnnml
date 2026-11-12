"""Recovery preparation cancellation never turns into a failed retry source."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_delivery_dispatch as dispatch
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_delivery_failure import inspect_closed_delivery_cancellation
from dsnnml.service.tpe_failure_completion import (
    close_delivery_cancellation,
    close_delivery_failure,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_dispatch import _source_and_retry
from tests.service.test_tpe_delivery_reservation import (
    _preparation_fault_worker,
    _verification_fault_worker,
)
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("historical,mode,status", [
    (False, "failed", "canceled"), (True, "complete", "canceled"),
    (True, "interrupted", "canceled"), (True, "failed", "succeeded"),
])
def test_canceled_history_rejects_nonfailure_or_live_modes(historical, mode, status):
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        _inspect_delivery_preparation_settlement,
    )

    with pytest.raises(ValueError, match="historical failed-stage accounting"):
        _inspect_delivery_preparation_settlement(None, None, None, None, stage="verification",
            mode=mode, historical=historical, closed_status=status)


def _verification_canceled(context):
    return _verification_fault_worker(context, crash=False, cancel=True)


def _preparation_canceled(context):
    return _preparation_fault_worker(context, crash=False, cancel=True)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_real_recovery_preparation_cancel_preserves_evidence(tmp_path, monkeypatch, stage):
    repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
    source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    monkeypatch.setattr(dispatch, "_" + stage + "_worker",
                        _verification_canceled if stage == "verification" else _preparation_canceled)
    with pytest.raises(CancellationRequested) as raised:
        dispatch.execute_delivery_retry(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    bill = repo.get_run(root.name)["tpe_preparation_settlement"]
    assert bill["error_type"] == "CancellationRequested" and bill["phase"] == "failed"
    before = repo.get_run(root.name)
    with pytest.raises(ValueError, match="canceled lifecycle"):
        close_delivery_failure(repo, tmp_path, root.name, error="not failure")
    assert repo.get_run(root.name) == before
    final, reused = close_delivery_cancellation(repo, tmp_path, root.name, reason="cancel preparation")
    assert not reused and final["status"] == "canceled" and final["tpe_preparation_settlement"] == bill
    proof = inspect_closed_delivery_cancellation(ReadOnlyRunRepository(repo.db_path), tmp_path, root.name)
    assert proof["phase"] == "canceled" and proof["stage"] == stage
    assert proof["charged_seconds"] == bill["charged_seconds"]
    files = _files(root)
    assert close_delivery_cancellation(repo, tmp_path, root.name, reason="cancel preparation") == (final, True)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden-retry"))
    assert _files(root) == files
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
