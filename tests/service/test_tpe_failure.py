"""Actual repository authority and replica checks; numerical inspectors mocked."""

import copy
import json

import pytest

from dsnnml.service import tpe_failure as failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_preparation_supervision import setup


@pytest.mark.parametrize("point", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_canceled_retry_close_repairs_only_owned_replica(tmp_path, monkeypatch, point):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service.tpe_failure_completion import close_training_retry_cancellation
    from tests.service.test_tpe_retry_registration import child

    repo, root, _, _ = fixture(tmp_path, monkeypatch, phase="canceled")

    class Stop:
        def raise_if_requested(self, phase):
            if point == phase:
                raise CancellationRequested("close interrupted", phase)

    if point:
        with pytest.raises(CancellationRequested):
            close_training_retry_cancellation(repo, tmp_path, root.name, reason="stop", cancellation_token=Stop())
        assert repo.get_run(root.name)["status"] == ("running" if point.endswith("before_commit") else "canceled")
    final, reused = close_training_retry_cancellation(repo, tmp_path, root.name, reason="stop")
    assert final["status"] == "canceled" and reused == bool(point)
    files = _files(root)
    assert close_training_retry_cancellation(repo, tmp_path, root.name, reason="stop") == (final, True)
    assert failure.inspect_closed_training_retry_cancellation(repo, tmp_path, root.name)["phase"] == "canceled"
    source = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=source, initial_run=child(source, "not-failed"))
    assert _files(root) == files and repo.get_run(root.name) == final


@pytest.mark.parametrize("stage,phase", [("training", phase) for phase in (
    "failed", "interrupted", "trials_completed", "preclaim_stopped")]
    + [("verification", "failed"), ("preparation", "canceled")])
def test_cancellation_cannot_substitute_other_outcomes(tmp_path, monkeypatch, stage, phase):
    from dsnnml.service.tpe_failure_completion import close_training_retry_cancellation

    repo, root, _, _ = fixture(tmp_path, monkeypatch, stage, phase)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close_training_retry_cancellation(repo, tmp_path, root.name, reason="not cancellation")
    assert repo.get_run(root.name) == before and _files(root) == files


def fixture(tmp_path, monkeypatch, stage="training", phase="failed"):
    repo, order, request, root = setup(tmp_path, "verification")
    report = {"phase": phase, "charged_seconds": 20., "remaining_seconds": 100., "reserved_epochs": 3,
              "settlement_performed": False, "recovery_authorized": False}
    if stage != "training":
        report["stage"] = stage
        failure._paths(root, stage)[0].write_text("{}")
    field = "tpe_supervised_settlement" if stage == "training" else "tpe_retry_preparation_settlement"
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), field: {**report, "settlement_performed": True}})
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(repo.get_run(root.name)))
    monkeypatch.setattr(failure, "load_retry_prepared", lambda *a: {})
    for name in ("inspect_retry_preparation_failure", "inspect_retry_settlement", "inspect_interrupted_retry",
                 "inspect_uncommitted_retry", "inspect_preclaim_retry"):
        monkeypatch.setattr(failure, name, lambda *a, **k: copy.deepcopy(report))
    return repo, root, field, report


@pytest.mark.parametrize("stage,phase", [("training", phase) for phase in (
    "failed", "canceled", "interrupted", "claimed_unstarted", "commit_uncertain", "preclaim_stopped")]
    + [(stage, phase) for stage in ("verification", "preparation") for phase in ("failed", "unclaimed", "interrupted")])
def test_failure_proposal_is_read_only_not_closure_permission(tmp_path, monkeypatch, stage, phase):
    repo, root, field, report = fixture(tmp_path, monkeypatch, stage, phase)
    before, files = repo.get_run(root.name), _files(root)
    result = failure.inspect_training_retry_failure(repo, tmp_path, root.name)
    assert result["stage"] == stage and result["phase"] == phase and result["bill_field"] == field
    assert result["charged_seconds"] == report["charged_seconds"]
    assert not any(result[key] for key in ("closure_authorized", "recovery_authorized", "writes_performed"))
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["missing", "two_bills", "unsettled", "completed", "later_delivery", "closed",
                                   "cost", "replica", "ancestor_race", "replica_race"])
def test_failure_requires_current_matching_settlement(tmp_path, monkeypatch, fault):
    repo, root, field, report = fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    if fault == "missing":
        del run[field]
    elif fault == "two_bills":
        run["tpe_retry_preparation_settlement"] = dict(run[field])
    elif fault == "unsettled":
        run[field]["settlement_performed"] = False
    elif fault == "completed":
        run[field]["phase"] = "trials_completed"
    elif fault == "later_delivery":
        run["tpe_delivery_reservation"] = {}
    elif fault == "closed":
        run["status"] = "failed"
    elif fault == "cost":
        report["charged_seconds"] += 1
    elif fault == "replica":
        (root / "status.json").write_text("{}")
    else:
        def racing(*args, **kwargs):
            if fault == "ancestor_race":
                repo.upsert_run({**repo.get_run("run"), "changed": True})
            else:
                (root / "status.json").write_text("{}")
            return copy.deepcopy(report)
        monkeypatch.setattr(failure, "inspect_retry_settlement", racing)
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    with pytest.raises(ValueError):
        failure.inspect_training_retry_failure(repo, tmp_path, root.name)
