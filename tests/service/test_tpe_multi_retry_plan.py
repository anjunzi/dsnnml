"""Real vector checkpoints: read-only recovery planning, no restore permission."""

import copy
import os
from dataclasses import replace
from functools import partial

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_journal import TPEProposalJournal
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_plan import _validate_completed_progress, plan_multi_tpe_retry
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def _stop(context, *, completed):
    class Stop:
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == ("tpe_before_trials_finish" if completed else "cnn_epoch_complete"):
                raise OSError("owned checkpoint stop")
    return dispatch._search_worker(replace(context, cancellation_token=Stop()))


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("completed,limit", [(False, 256), (True, 256), (False, 2)])
def test_actual_vector_plan_checks_progress_and_charges_replay_without_writing(tmp_path, monkeypatch, completed, limit):
    repo, root = setup(tmp_path, max_reserved_epochs=limit)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=completed))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned checkpoint stop")
    source = repo.get_run_with_order("run")
    proposal = child(source, "plan")
    repo.reserve_retry(source=source, initial_run=proposal)
    _status(repo, tmp_path / proposal["job_id"], proposal, "running")
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    if limit == 2:
        with pytest.raises(TimeoutError, match="cumulative epoch budget"):
            plan_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
        assert _files(tmp_path) == before and repo.get_run_with_order("run") == source
        return
    plan = plan_multi_tpe_retry(repo, tmp_path, "run", proposal["job_id"])
    assert plan["version"] == "tpe-multi-retry-plan-v1"
    assert not plan["recovery_authorized"] and not plan["reservation_performed"]
    assert plan["prior_reserved_epochs"] == 2
    assert plan["replay_reserved_epochs"] == (0 if completed else 1)
    assert plan["planned_reserved_epochs"] == (2 if completed else 3)
    assert 0 < plan["remaining_seconds_after_verification"] <= plan["authority"]["remaining_seconds"]
    assert len(plan["candidates"]) == 1 and not plan["candidates"][0]["progress"]["training_performed"]
    if completed:
        prepared = prepare_multi_tpe_order(source["order"], root, "run")
        snapshot = TPEProposalJournal(root / "tpe/journal", plan["authority"]["identity"]).read()
        event, receipt = snapshot["state"]["history"][0], snapshot["state"]["receipts"][0]
        for key in ("best_val_loss", "trainable_parameter_count", "best_epoch", "completed_epoch"):
            progress = copy.deepcopy(plan["candidates"][0]["progress"])
            progress[key] += 1
            with pytest.raises(ValueError):
                _validate_completed_progress(plan["authority"]["identity"], prepared["spec"], event, receipt, progress, multi=True)
    assert _files(tmp_path) == before and repo.get_run_with_order("run") == source
