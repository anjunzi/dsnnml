"""Actual CPU failed/canceled child closure and database-first replay."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_retry_failure import (
    close_seeded_retry_training,
    inspect_closed_seeded_training_source,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_queue import _StopAt
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


def _cancel_worker(context):
    from dsnnml.service.tpe_seed_dispatch import _seeded_retry_worker

    class BeforeTraining(CancellationToken):
        def raise_if_requested(self, point=""):
            if point == "seeded_retry_before_training":
                raise CancellationRequested("child training canceled", point)
            return super().raise_if_requested(point)

    context.cancellation_token = BeforeTraining()
    return _seeded_retry_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU stopped child")
@pytest.mark.parametrize("outcome", ["failed", "canceled", "interrupted"])
@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_close_and_replay_actual_stopped_training(tmp_path, monkeypatch, outcome, point):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker,
                       max_reserved_epochs=8 if outcome == "failed" else 12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    if outcome == "canceled":
        monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker", _cancel_worker)
    elif outcome == "interrupted":
        from tests.service.test_tpe_seed_dispatch import _crash_after_seed_worker

        monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker", _crash_after_seed_worker)
    with pytest.raises((NodeExecutionError, CancellationRequested)):
        execute_owned_seeded_retry(repository, tmp_path, "child")
    source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
    before = repository.get_run("child")
    args = dict(outcome=outcome, error="verified training " + outcome)
    status = "failed" if outcome == "interrupted" else outcome
    with pytest.raises(ValueError):
        close_seeded_retry_training(repository, tmp_path, "child",
            outcome="canceled" if outcome == "failed" else "failed", error="wrong phase")
    assert repository.get_run("child") == before
    if point:
        with pytest.raises(CancellationRequested):
            close_seeded_retry_training(repository, tmp_path, "child", cancellation_token=_StopAt(point), **args)
        assert repository.get_run("child")["status"] == ("running" if point == "tpe_failure_before_commit" else status)
    final, reused = close_seeded_retry_training(repository, tmp_path, "child", **args)
    assert final["status"] == status and reused == bool(point)
    closed_files = _files(tmp_path / "child")
    assert close_seeded_retry_training(repository, tmp_path, "child", **args) == (final, True)
    if outcome != "canceled":
        proof = inspect_closed_seeded_training_source(repository, tmp_path, "child")
        assert proof["reserved_epochs"] == final["tpe_seed_supervised_settlement"]["reserved_epochs"]
        assert proof["charged_seconds"] == final["tpe_seed_supervised_settlement"]["charged_seconds"]
        assert proof["inherited_replay_reserved_epochs"] == 1
        assert proof["recovery_authorized"] is False and proof["writes_performed"] is False
        if outcome == "interrupted" and point is None:
            from dsnnml.service.tpe_seed_retry_plan import plan_closed_seeded_descendant

            plan = plan_closed_seeded_descendant(repository, tmp_path, "child")
            fresh = sum(seed["additional_reserved_epochs"] for seed in plan["cost"]["seeds"])
            assert plan["cost"]["replay_reserved_epochs"] == 1 + fresh
            assert plan["cost"]["planned_reserved_epochs"] == proof["reserved_epochs"] + fresh
            assert plan["authority"]["charged_seconds"] == proof["charged_seconds"]
            assert 0 < plan["remaining_seconds_after_verification"] < proof["remaining_seconds"]
            assert plan["recovery_authorized"] is False and plan["reservation_performed"] is False
    else:
        with pytest.raises(ValueError):
            inspect_closed_seeded_training_source(repository, tmp_path, "child")
    assert _files(tmp_path / "child") == closed_files
    assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files
    receipt = tmp_path / "child/seeded-tpe-retry-exit.json"
    receipt.write_text("{}")
    damaged = _files(tmp_path / "child")
    with pytest.raises(ValueError):
        close_seeded_retry_training(repository, tmp_path, "child", **args)
    with pytest.raises(ValueError):
        inspect_closed_seeded_training_source(repository, tmp_path, "child")
    assert repository.get_run("child") == final and _files(tmp_path / "child") == damaged
