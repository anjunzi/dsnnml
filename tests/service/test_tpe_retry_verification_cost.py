"""Read-only cost proofs with simulated numerics and real SQLite/file bindings."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_tpe_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_supervision import prepared
from tests.service.test_tpe_supervision import simulated_stop


def cost_fixture(tmp_path, monkeypatch, upper=5.):
    repo, order, request, root, owner = prepared(tmp_path, "verification")
    plan = {"authority": {"identity": "simulated", "charged_seconds": 20., "remaining_seconds": 100.},
            "planned_reserved_epochs": 3, "verification_elapsed_seconds": .01}
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_tpe_retry", lambda *a, **k: copy.deepcopy(plan))
    monkeypatch.setattr(supervision, "plan_tpe_retry", lambda *a, **k: copy.deepcopy(plan))
    owner.arm()
    reserve_tpe_retry(repo, tmp_path, "run", root.name)
    stopped = simulated_stop()
    stopped["elapsed_seconds"] = upper
    owner.record(stopped)
    return repo, order, request, root, owner, plan


@pytest.mark.parametrize("upper", [5., 150.])
def test_supervised_cost_replaces_observed_time_without_mutation_or_authorization(tmp_path, monkeypatch, upper):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch, upper)
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    report = supervision.inspect_retry_verification_cost(repo, request, order, owner.baseline)
    assert report["charged_seconds"] == 20. + upper
    assert report["remaining_seconds"] == max(0., 100. - upper)
    assert report["reserved_epochs"] == 3 and report["time_budget_exhausted"] == (upper >= 100.)
    assert not report["settlement_performed"] and not report["recovery_authorized"]
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot


@pytest.mark.parametrize("fault", ["source", "child", "plan", "cost", "upper", "receipt", "cancel"])
def test_cost_rejects_changed_binding_or_accounting_without_writes(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, plan = cost_fixture(tmp_path, monkeypatch)
    token = CancellationToken()
    if fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] = 4
    elif fault in {"cost", "upper"}:
        run = repo.get_run(root.name)
        if fault == "cost":
            run[FIELD]["charged_seconds"] = 0.
        else:
            run[FIELD].update(verification_elapsed_seconds=6., charged_seconds=26., remaining_seconds=94.)
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault == "receipt":
        (root / "tpe-retry-verification-exit.json").write_text("{}")
    else:
        token.request("cancel cost observation")
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        supervision.inspect_retry_verification_cost(repo, request, order, owner.baseline, cancellation_token=token)
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot
