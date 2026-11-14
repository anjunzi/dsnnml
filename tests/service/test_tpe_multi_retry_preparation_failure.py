"""Vector preparation failures: real authority/owner receipts, simulated numerics."""

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_verification import cost_fixture
from tests.service.test_tpe_supervision import simulated_stop


def fixture(tmp_path, monkeypatch, stage, mode, upper=5., abnormal=False):
    repo, order, request, root, owner, plan = cost_fixture(tmp_path, monkeypatch, upper if stage == "verification" else 5.)
    # The fake plan has no numerical source; this suite tests ledger controls only.
    plan["authority"]["reserved_epochs"] = 2
    if stage == "preparation":
        # Existing reserved result must match the updated synthetic plan.
        run = repo.get_run(root.name)
        run[FIELD]["plan"] = plan.copy()
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
        supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline)
        owner = supervision.MultiTPERetryPreparationStopRecorder(repo, request, order, stage=stage)
        owner.arm()
        stop = simulated_stop()
        stop["elapsed_seconds"] = upper
        if abnormal:
            stop["tree"]["exitcode"] = 85
        owner.record(stop)
        base = {**owner.baseline["authorities"][-1]["run"][FIELD], "phase": "preparing"}
    else:
        base = {"version": "tpe-multi-retry-reservation-v1", "phase": "verifying",
                "source_run_id": "run", "child_run_id": root.name, "recovery_authorized": False}
        if abnormal:
            # Deterministic owner evidence fixture, not a real process claim.
            import json
            path = root / "tpe-retry-verification-exit.json"
            receipt = json.loads(path.read_text())
            receipt["stopped"]["tree"]["exitcode"] = 85
            path.write_text(json.dumps(receipt))
    initial = owner.baseline["authorities"][-1]["run"]
    run = dict(initial)
    if mode != "unclaimed":
        run[FIELD] = base
    if mode == "failed":
        run[FIELD] = {**base, "phase": stage + "_failed", stage + "_elapsed_seconds": 1., "error_type": "OSError"}
        if stage == "preparation":
            budget = initial[supervision.SUCCESS]["verification"]["report"]
            run[FIELD].update(charged_seconds=budget["charged_seconds"] + 1., remaining_seconds=budget["remaining_seconds"] - 1.)
    elif mode == "committed_unconfirmed":
        if stage == "verification":
            run[FIELD] = {**base, "phase": "reserved", "plan": plan.copy(), "verification_elapsed_seconds": 1.,
                          "charged_seconds": 21., "remaining_seconds": 99., "reserved_epochs": 3}
        else:
            budget = initial[supervision.SUCCESS]["verification"]["report"]
            run[FIELD] = {**base, "phase": "prepared", "imports": [], "inherited_journal": {},
                          "preparation_elapsed_seconds": 1., "charged_seconds": budget["charged_seconds"] + 1.,
                          "remaining_seconds": budget["remaining_seconds"] - 1.}
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    return repo, order, request, root, owner


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["unclaimed", "interrupted", "failed", "committed_unconfirmed"])
@pytest.mark.parametrize("upper", [5., 150.])
def test_vector_preparation_cost_retains_budget_without_approving_imports(tmp_path, monkeypatch, stage, mode, upper):
    repo, order, request, root, owner = fixture(tmp_path, monkeypatch, stage, mode, upper, abnormal=mode == "committed_unconfirmed")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    report = supervision.inspect_multi_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    base = 20. if stage == "verification" else 25.
    assert report["charged_seconds"] == base + upper and report["remaining_seconds"] == max(0., 120. - base - upper)
    assert report["reserved_epochs"] == (2 if stage == "verification" and mode != "committed_unconfirmed" else 3)
    assert not any(report[key] for key in ("settlement_performed", "recovery_authorized", "import_authorized"))
    assert repo.get_run(root.name) == before and _files(root) == files
    bill, reused = supervision.settle_multi_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    assert not reused and bill == {**report, "settlement_performed": True}
    assert supervision.settle_multi_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode) == (bill, True)
    final, reused = close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned synthetic preparation failure")
    assert not reused and final["status"] == "failed"
    assert final[supervision.SETTLEMENT] == bill
    if FIELD in before:
        assert final[FIELD] == before[FIELD]
    else:
        assert FIELD not in final
    assert close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned synthetic preparation failure") == (final, True)


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["normal_exit", "cost", "phase", "extra", "source"])
def test_unconfirmed_commit_never_substitutes_for_success_or_bad_accounting(tmp_path, monkeypatch, stage, fault):
    repo, order, request, root, owner = fixture(tmp_path, monkeypatch, stage, "committed_unconfirmed", abnormal=fault != "normal_exit")
    run = repo.get_run(root.name)
    if fault == "cost":
        run[FIELD]["charged_seconds"] = 0.
    elif fault == "phase":
        run[FIELD]["phase"] = "preparation_failed" if stage == "preparation" else "verification_failed"
    elif fault == "extra":
        run[FIELD]["unknown"] = True
    elif fault == "source":
        run[FIELD]["source_run_id"] = "other"
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.settle_multi_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode="committed_unconfirmed")
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("settle", [False, True])
def test_sealed_scalar_handoff_does_not_open_vector_recovery(tmp_path, monkeypatch, settle):
    repo, order, request, root, owner = fixture(tmp_path, monkeypatch, "verification", "committed_unconfirmed")
    supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline)
    before, files = repo.get_run(root.name), _files(root)
    assert set(before[supervision.SUCCESS]) == {"verification"}
    inspect = (supervision.settle_multi_retry_preparation_failure if settle else
               supervision.inspect_multi_retry_preparation_failure)
    with pytest.raises(ValueError, match="supported explicit stop mode"):
        inspect(repo, request, order, owner.baseline, stage="verification", mode="sealed_unstarted")
    assert repo.get_run(root.name) == before and _files(root) == files
