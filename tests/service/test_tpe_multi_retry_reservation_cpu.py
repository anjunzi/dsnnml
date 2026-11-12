"""Actual stopped vector checkpoints through one-shot SQLite reservation."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_multi_tpe_retry
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("completed,limit", [(False, 256), (True, 256), (False, 2)])
def test_actual_vector_plan_claim_and_settlement(tmp_path, monkeypatch, completed, limit):
    repo, root = setup(tmp_path, max_reserved_epochs=limit)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=completed))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned checkpoint stop")
    source = repo.get_run_with_order("run")
    proposal = child(source, "reserve-vector")
    repo.reserve_retry(source=source, initial_run=proposal)
    _status(repo, tmp_path / proposal["job_id"], proposal, "running")
    source_files = _files(root)
    child_files = _files(tmp_path / proposal["job_id"])
    _forbid_writes(monkeypatch)
    if limit == 2:
        with pytest.raises(TimeoutError, match="cumulative epoch budget"):
            reserve_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
        result = repo.get_run(proposal["job_id"])[FIELD]
        assert result["phase"] == "verification_failed"
        assert result["verification_elapsed_seconds"] > 0
    else:
        result = reserve_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
        assert repo.get_run(proposal["job_id"])[FIELD] == result
        assert result["phase"] == "reserved" and not result["recovery_authorized"]
        assert result["reserved_epochs"] == (2 if completed else 3)
        assert result["plan"]["version"] == "tpe-multi-retry-plan-v1"
        authority = result["plan"]["authority"]
        assert result["charged_seconds"] == authority["charged_seconds"] + result["verification_elapsed_seconds"]
        assert 0 < result["remaining_seconds"] < authority["remaining_seconds"]
    with pytest.raises(OrderConflictError):
        reserve_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
    assert repo.get_run_with_order("run") == source and _files(root) == source_files
    assert _files(tmp_path / proposal["job_id"]) == child_files
