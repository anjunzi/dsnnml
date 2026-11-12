"""Real supervised interruption after minimal CPU progress, not timing guesses."""

import os
import time

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import SETTLEMENT_FIELD, settle_seeded_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


def _wait_after_seed(context):
    import dsnnml.service.tpe_seed_retry_execution as execution
    from dsnnml.service.tpe_seed_dispatch import _seeded_retry_worker

    original = execution.execute_cnn_field
    def paused(*args, **kwargs):
        original(*args, **kwargs)
        (context.runtime.local_workspace() / "test-seed-paused").touch(exist_ok=False)
        until = time.monotonic() + 45
        while time.monotonic() < until:
            context.cancellation_token.raise_if_requested("test_after_seed_pause")
            time.sleep(.02)
        raise RuntimeError("test owner did not stop the paused worker")
    execution.execute_cnn_field = paused
    return _seeded_retry_worker(context)


class _CancelAtMarker(CancellationToken):
    def __init__(self, marker):
        super().__init__()
        self.marker = marker

    @property
    def is_requested(self):
        if self.marker.exists():
            self.request("test cancel after actual seed training")
        return super().is_requested


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU controls")
@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_running_stop_keeps_progress_and_supervised_budget(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    prepared = repository.get_run("child")[SEED_RETRY_FIELD]
    before, source = _files(tmp_path / "run"), repository.get_run_with_order("run")
    marker = tmp_path / "child/test-seed-paused"
    monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker", _wait_after_seed)
    if mode == "timeout":
        def shorter(**kwargs):
            return NodeProcessExecutor(**{**kwargs, "timeout_seconds": 20})
        monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch.NodeProcessExecutor", shorter)
    token = _CancelAtMarker(marker) if mode == "cancel" else None
    with pytest.raises(CancellationRequested if mode == "cancel" else NodeExecutionError) as failure:
        execute_owned_seeded_retry(repository, tmp_path, "child", cancellation_token=token)
    assert marker.exists(), "test must stop after training, not while importing Python"
    run = repository.get_run("child")
    report = run[SETTLEMENT_FIELD]
    assert report == failure.value.seeded_supervised_settlement
    assert report["phase"] == ("execution_canceled" if mode == "cancel" else "execution_interrupted")
    assert report["reserved_epochs"] == 3 and report["pending_seed_journal_sha256"]
    assert report["charged_seconds"] == prepared["charged_seconds"] + report["execution_seconds_upper_bound"]
    assert not report["delivery_performed"] and not report["recovery_authorized"]
    assert run["status"] == "running"
    assert _files(tmp_path / "run") == before and repository.get_run_with_order("run") == source
    if mode == "cancel":
        # Restore the pre-settlement test fixture with privileged writes only,
        # then cancel after SQL upsert but before transaction commit.
        without_report = {k: v for k, v in run.items() if k != SETTLEMENT_FIELD}
        with repository._connect() as connection:
            repository._upsert_run(connection, without_report)
        original_upsert = repository._upsert_run
        canceled = CancellationToken()
        def cancel_before_commit(connection, value):
            original_upsert(connection, value)
            if SETTLEMENT_FIELD in value:
                canceled.request("rollback supervised settlement")
        monkeypatch.setattr(repository, "_upsert_run", cancel_before_commit)
        context = prepare_seeded_tpe_order(source["order"], tmp_path / "child", "child")["context"]
        request = NodeExecutionRequest(f"child:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        with pytest.raises(CancellationRequested, match="rollback supervised settlement"):
            settle_seeded_retry(repository, request, source["order"], prepared, cancellation_token=canceled)
        assert repository.get_run("child") == without_report
