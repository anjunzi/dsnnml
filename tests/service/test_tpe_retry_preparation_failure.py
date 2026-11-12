"""Failure cost proofs: real SQLite/owner receipts, simulated source numerics."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_verification_cost import cost_fixture
from tests.service.test_tpe_supervision import simulated_stop


def setup(tmp_path, monkeypatch, stage, mode, upper=5.):
    repo, order, request, root, owner, plan = cost_fixture(tmp_path, monkeypatch, upper if stage == "verification" else 5.)
    if stage == "preparation":
        supervision.seal_retry_verification_success(repo, request, order, owner.baseline)
        owner = supervision.TPERetryPreparationStopRecorder(repo, request, order, stage=stage)
        owner.arm()
        stop = simulated_stop()
        stop["elapsed_seconds"] = upper
        owner.record(stop)
        base = {**owner.baseline["authorities"][-1]["run"][FIELD], "phase": "preparing"}
    else:
        plan["authority"]["reserved_epochs"] = 2
        base = {"version": "tpe-retry-reservation-v1", "phase": "verifying",
                "source_run_id": "run", "child_run_id": root.name, "recovery_authorized": False}
    initial = owner.baseline["authorities"][-1]["run"]
    run = dict(initial)
    if mode != "unclaimed":
        run[FIELD] = base
    if mode == "failed":
        run[FIELD] = {**base, "phase": stage + "_failed", stage + "_elapsed_seconds": 1., "error_type": "ValueError"}
        if stage == "preparation":
            budget = initial[supervision.SUCCESS]["verification"]["report"]
            run[FIELD].update(charged_seconds=budget["charged_seconds"] + 1.,
                              remaining_seconds=max(0., budget["remaining_seconds"] - 1.))
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    return repo, order, request, root, owner, plan


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["unclaimed", "interrupted", "failed"])
@pytest.mark.parametrize("upper", [5., 150.])
def test_failure_cost_is_cumulative_read_only_and_does_not_approve_imports(tmp_path, monkeypatch, stage, mode, upper):
    repo, order, request, root, owner, _ = setup(tmp_path, monkeypatch, stage, mode, upper)
    before, files = repo.get_run(root.name), _files(root)
    report = supervision.inspect_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    base = 20. if stage == "verification" else 25.
    assert report["charged_seconds"] == base + upper
    assert report["remaining_seconds"] == max(0., 120. - base - upper)
    assert report["reserved_epochs"] == (2 if stage == "verification" else 3)
    assert report["stage_seconds_observed"] == (1. if mode == "failed" else None)
    assert not any(report[key] for key in ("settlement_performed", "recovery_authorized", "import_authorized"))
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["source", "child", "clock", "error", "mode", "receipt", "cancel", "plan"])
def test_failure_cost_rejects_changed_or_ambiguous_evidence(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, plan = setup(tmp_path, monkeypatch, "preparation", "failed")
    token = CancellationToken()
    if fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault in {"clock", "error"}:
        run = repo.get_run(root.name)
        run[FIELD]["preparation_elapsed_seconds" if fault == "clock" else "error_type"] = 6. if fault == "clock" else ""
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault == "receipt":
        (root / "tpe-retry-preparation-exit.json").write_text("{}")
    elif fault == "cancel":
        token.request("cancel failure proof")
    elif fault == "plan":
        plan["planned_reserved_epochs"] += 1
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        supervision.inspect_retry_preparation_failure(repo, request, order, owner.baseline, stage="preparation",
            mode="interrupted" if fault == "mode" else "failed", cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files
