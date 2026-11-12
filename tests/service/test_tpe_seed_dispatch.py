"""Actual Windows retry ownership, separately from final delivery success."""

import copy
import os

import pytest

from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_retry_supervision import inspect_seeded_retry_stopped
from dsnnml.service.tpe_seed_settlement import SETTLEMENT_FIELD, settle_seeded_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker
from tests.service.test_tpe_supervision import _crashed


def _crash_after_seed_worker(context):
    import dsnnml.service.tpe_seed_retry_execution as execution
    from dsnnml.service.tpe_seed_dispatch import _seeded_retry_worker

    original = execution.execute_cnn_field
    def crash_after_training(*args, **kwargs):
        original(*args, **kwargs)
        os._exit(85)
    execution.execute_cnn_field = crash_after_training
    return _seeded_retry_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU retry")
@pytest.mark.parametrize("mode", ["success", "budget", "crashed", "executing"])
def test_owned_retry_stop_is_not_delivery_success(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker,
                       max_reserved_epochs=8 if mode == "budget" else 12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    prepared = copy.deepcopy(repository.get_run("child")[SEED_RETRY_FIELD])
    source = repository.get_run_with_order("run")
    before = _files(tmp_path / "run")
    context = prepare_seeded_tpe_order(source["order"], tmp_path / "child", "child")["context"]
    request = NodeExecutionRequest(f"child:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    interrupted = mode in {"crashed", "executing"}
    if interrupted:
        monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker",
                            _crashed if mode == "crashed" else _crash_after_seed_worker)
    if mode == "success":
        result = execute_owned_seeded_retry(repository, tmp_path, "child")
        assert result["result"]["phase"] == "trials_completed"
        assert result["result"]["reserved_epochs"] == 9
        assert not result["result"]["delivery_performed"] and result["settlement_performed"]
    else:
        with pytest.raises(NodeExecutionError, match="epoch budget" if mode == "budget" else None) as failure:
            execute_owned_seeded_retry(repository, tmp_path, "child")
        if mode == "budget":
            assert failure.value.seeded_supervised_settlement["phase"] == "execution_failed"
        else:
            assert failure.value.seeded_supervised_settlement["phase"] == (
                "preclaim_stopped" if mode == "crashed" else "execution_interrupted")
    stopped = inspect_seeded_retry_stopped(request, source["order"], prepared)
    assert stopped["tree_exit_status"] == "observed_empty_owned_job"
    assert stopped["exitcode"] == (85 if interrupted else 0)
    assert not stopped["timed_out"] and not stopped["recovery_authorized"]
    current = repository.get_run("child")
    assert current["status"] == "running"  # A stopped tree is not a successful model.
    assert current[SEED_RETRY_FIELD]["phase"] == {
        "success": "trials_completed", "budget": "execution_failed", "crashed": "prepared",
        "executing": "executing"}[mode]
    assert _files(tmp_path / "run") == before and repository.get_run_with_order("run") == source
    with pytest.raises((ValueError, FileExistsError, NodeExecutionError)):
        execute_owned_seeded_retry(repository, tmp_path, "child")
    changed = copy.deepcopy(prepared)
    changed["remaining_seconds"] += 1
    with pytest.raises(ValueError):
        inspect_seeded_retry_stopped(request, source["order"], changed)
    if interrupted:
        with pytest.raises(ValueError, match="committed execution terminal"):
            settle_seeded_retry(repository, request, source["order"], prepared)
        report = settle_seeded_retry(repository, request, source["order"], prepared, interrupted=True)
        assert report == failure.value.seeded_supervised_settlement
        assert report["terminal_sha256"] is None and report["execution_seconds_observed"] is None
        assert report["reserved_epochs"] == 3 and report["claim_sha256"]
        assert report["pending_seed_journal_sha256"]
        assert not report["delivery_performed"] and not report["recovery_authorized"]
        assert report["charged_seconds"] == prepared["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
        if mode == "executing":
            from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
            from dsnnml.service.tpe_seed_retry_plan import (
                open_seeded_search,
                seeded_candidate_context,
            )

            compiled = prepare_seeded_tpe_order(source["order"], tmp_path / "child", "child")
            search = open_seeded_search(compiled)
            cost = inspect_seed_replay_cost(search, lambda journal, seed: seeded_candidate_context(compiled, journal, seed))
            assert cost["seeds"][0]["progress"]["completed_epoch"] == 2
            assert search.read()["decision"]["status"] == "resume_pending"
        assert _files(tmp_path / "run") == before and repository.get_run_with_order("run") == source
        return
    with pytest.raises(ValueError, match="exact uncommitted"):
        settle_seeded_retry(repository, request, source["order"], prepared, interrupted=True)
    report = settle_seeded_retry(repository, request, source["order"], prepared)
    assert report["settlement_performed"] and not report["recovery_authorized"]
    assert report["charged_seconds"] == prepared["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert report["execution_seconds_upper_bound"] >= report["execution_seconds_observed"]
    assert report["reserved_epochs"] == (9 if mode == "success" else 7)
    assert report["phase"] == current[SEED_RETRY_FIELD]["phase"]
    assert settle_seeded_retry(repository, request, source["order"], prepared) == report
    assert repository.get_run("child")["status"] == "running"
    assert _files(tmp_path / "run") == before and repository.get_run_with_order("run") == source
    # Exact accounting/terminal matching rejects tampering even after settlement.
    changed_run = repository.get_run("child")
    changed_run[SEED_RETRY_FIELD]["reserved_epochs"] += 1
    # Deliberate privileged corruption; ordinary status updates protect these fields.
    with repository._connect() as connection:
        repository._upsert_run(connection, changed_run)
    with pytest.raises(ValueError, match="cumulative budget"):
        settle_seeded_retry(repository, request, source["order"], prepared)
    assert repository.get_run("child")[SETTLEMENT_FIELD] == report
