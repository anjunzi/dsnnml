"""Vector stopped training source evidence; never candidate restore/admission."""

import os

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_retry_authority import (
    inspect_multi_tpe_retry_authority,
    inspect_tpe_retry_authority,
)
from dsnnml.service.tpe_supervision import inspect_stopped_multi_tpe_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_multi_supervised_training import _fail_training
from tests.service.test_tpe_retry_registration import child


def test_descendant_training_source_cannot_bypass_missing_cumulative_bill(tmp_path):
    repo, _, source = _source(tmp_path)
    second = child(source, "second")
    repo.reserve_retry(source=source, initial_run=second)
    source = _status(repo, tmp_path / second["job_id"], second, "failed")
    third = child(source, "third")
    repo.reserve_retry(source=source, initial_run=third)
    _status(repo, tmp_path / third["job_id"], third, "running")
    before = _files(tmp_path)
    with pytest.raises(ValueError, match="cumulative retry settlement"):
        inspect_multi_tpe_retry_authority(repo, tmp_path, second["job_id"], third["job_id"])
    assert _files(tmp_path) == before


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_actual_vector_stopped_training_root_is_read_only_and_not_authorization(tmp_path, monkeypatch):
    repo, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_search_worker", _fail_training)
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned first batch failure")
    source = repo.get_run_with_order("run")
    proposal = child(source, "training-source")
    repo.reserve_retry(source=source, initial_run=proposal)
    _status(repo, tmp_path / proposal["job_id"], proposal, "running")
    before = _files(tmp_path)
    with pytest.raises(ValueError):
        inspect_tpe_retry_authority(repo, tmp_path, "run", proposal["job_id"])
    evidence = inspect_stopped_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
    assert not evidence["recovery_authorized"] and evidence["authority_status"] == "verified"
    assert evidence["charged_seconds"] >= evidence["journal_observed_seconds"]
    assert evidence["remaining_seconds"] == max(0., 120 - evidence["charged_seconds"])
    assert evidence["stopped_receipt_sha256"] and evidence["phase"] == "failed"
    assert inspect_stopped_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"]) == evidence
    assert _files(tmp_path) == before and repo.get_run_with_order("run") == source
    # A missing owned stop may not be replaced by the failed Run status.
    stop = root / "tpe-supervised-exit.json"
    assert stop.exists()
    raw = stop.read_bytes()
    try:
        stop.write_bytes(b"{}")
        with pytest.raises(ValueError):
            inspect_stopped_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
    finally:
        stop.write_bytes(raw)
    assert _files(tmp_path) == before
