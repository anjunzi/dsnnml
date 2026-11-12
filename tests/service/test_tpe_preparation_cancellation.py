"""Preparation cancellation preserves stopped accounting and actual lifecycle."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_training_dispatch as dispatch
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_failure import inspect_closed_training_retry_cancellation
from dsnnml.service.tpe_failure_completion import (
    close_training_retry_cancellation,
    close_training_retry_failure,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_supervision import _preparation_failure_worker
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_training_dispatch import _source_and_retry


def _verification_canceled(context):
    return _preparation_failure_worker(context, "verification", "canceled")


def _import_canceled(context):
    return _preparation_failure_worker(context, "preparation", "canceled")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_real_preparation_cancellation_closes_without_failure_retry(tmp_path, monkeypatch, stage):
    repo, source_root, root = _source_and_retry(tmp_path)
    source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    monkeypatch.setattr(dispatch, "_" + stage + "_worker",
                        _verification_canceled if stage == "verification" else _import_canceled)
    with pytest.raises(CancellationRequested) as raised:
        dispatch.execute_training_retry(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    bill = repo.get_run(root.name)["tpe_retry_preparation_settlement"]
    assert bill["error_type"] == "CancellationRequested" and bill["phase"] == "failed"
    before = repo.get_run(root.name)
    with pytest.raises(ValueError, match="canceled lifecycle"):
        close_training_retry_failure(repo, tmp_path, root.name, error="not a failure")
    assert repo.get_run(root.name) == before
    final, reused = close_training_retry_cancellation(repo, tmp_path, root.name, reason="cancel preparation")
    assert not reused and final["status"] == "canceled"
    assert final["tpe_retry_preparation_settlement"] == bill
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = inspect_closed_training_retry_cancellation(reader, tmp_path, root.name)
    assert proof["stage"] == stage and proof["phase"] == "canceled"
    assert proof["charged_seconds"] == bill["charged_seconds"]
    files = _files(root)
    assert close_training_retry_cancellation(repo, tmp_path, root.name, reason="cancel preparation") == (final, True)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden-retry"))
    assert _files(root) == files
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
