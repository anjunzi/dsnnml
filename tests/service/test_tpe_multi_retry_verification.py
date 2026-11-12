"""Vector owner bindings and protected cost seals; synthetic numerical plans."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_multi_tpe_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_supervision import simulated_stop


def prepared(tmp_path):
    repo, _, source = _source(tmp_path)
    target = child(source, "verify-owner")
    repo.reserve_retry(source=source, initial_run=target)
    root = tmp_path / target["job_id"]
    _status(repo, root, target, "running")
    order = source["order"]
    context = prepare_multi_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = supervision.MultiTPERetryVerificationStopRecorder(repo, request, order)
    return repo, order, request, root, owner


def cost_fixture(tmp_path, monkeypatch, upper=5.):
    repo, order, request, root, owner = prepared(tmp_path)
    plan = {"version": "tpe-multi-retry-plan-v1",
            "authority": {"identity": "synthetic-vector", "charged_seconds": 20., "remaining_seconds": 100.},
            "planned_reserved_epochs": 3, "verification_elapsed_seconds": .01}
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_multi_tpe_retry", lambda *a, **k: copy.deepcopy(plan))
    monkeypatch.setattr(supervision, "plan_multi_tpe_retry", lambda *a, **k: copy.deepcopy(plan))
    owner.arm()
    reserve_multi_tpe_retry(repo, tmp_path, "run", root.name)
    stop = simulated_stop()
    stop["elapsed_seconds"] = upper
    owner.record(stop)
    return repo, order, request, root, owner, plan


@pytest.mark.parametrize("upper", [5., 150.])
def test_vector_cost_and_protected_seal_keep_original_plan(tmp_path, monkeypatch, upper):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch, upper)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_retry_verification_cost(repo, request, order, owner.baseline)
    report = supervision.inspect_multi_retry_verification_cost(repo, request, order, owner.baseline)
    assert report["charged_seconds"] == 20 + upper
    assert report["remaining_seconds"] == max(0., 100 - upper)
    assert report["reserved_epochs"] == 3 and report["time_budget_exhausted"] == (upper >= 100)
    assert not report["recovery_authorized"] and not report["settlement_performed"]
    assert repo.get_run(root.name) == before and _files(root) == files
    entry, reused = supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline)
    assert not reused and entry["result"] == before[FIELD] and not entry["dispatch_authorized"]
    assert entry["report"] == {**report, "settlement_performed": True}
    assert supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline) == (entry, True)
    assert supervision.load_multi_retry_verification_budget(repo, request, order, before[FIELD]) == entry["report"]
    for injection in ({}, {supervision.SUCCESS: None}, {supervision.SUCCESS: {"forged": True}}):
        repo.upsert_run({**before, **injection})
        assert repo.get_run(root.name)[supervision.SUCCESS] == {"verification": entry}
    assert repo.get_run(root.name)[FIELD] == before[FIELD] and _files(root) == files


def test_vector_budget_requires_seal_and_revalidates_during_import_claim(tmp_path, monkeypatch):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch)
    reserved = repo.get_run(root.name)[FIELD]
    with pytest.raises(ValueError):
        supervision.load_multi_retry_verification_budget(repo, request, order, reserved)
    entry, _ = supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline)
    run = repo.get_run(root.name)
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: {**reserved, "phase": "preparing"}})
    before, files = repo.get_run(root.name), _files(root)
    assert supervision.load_multi_retry_verification_budget(repo, request, order, reserved) == entry["report"]
    assert repo.get_run(root.name) == before and _files(root) == files
    # Import claiming does not permit a lower observed verification cost.
    changed = copy.deepcopy(before)
    changed[FIELD]["charged_seconds"] -= 1
    with repo._connect() as connection:
        repo._upsert_run(connection, changed)
    with pytest.raises(ValueError):
        supervision.load_multi_retry_verification_budget(repo, request, order, reserved)


def test_vector_budget_never_uses_unsupervised_worker_timing(tmp_path, monkeypatch):
    repo, order, request, root, owner = prepared(tmp_path)
    plan = {"authority": {"charged_seconds": 20., "remaining_seconds": 100.}, "planned_reserved_epochs": 3}
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_multi_tpe_retry", lambda *a, **k: plan)
    reserved = reserve_multi_tpe_retry(repo, tmp_path, "run", root.name)
    with pytest.raises(ValueError, match="owned success seal"):
        supervision.load_multi_retry_verification_budget(repo, request, order, reserved)


@pytest.mark.parametrize("fault", ["source", "child", "plan", "cost", "upper", "receipt", "ledger"])
def test_vector_proof_rejects_changed_evidence(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, plan = cost_fixture(tmp_path, monkeypatch)
    if fault in {"source", "child"}:
        key = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(key), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] += 1
    elif fault == "receipt":
        (root / "tpe-retry-verification-exit.json").write_text("{}")
    else:
        if fault == "ledger":
            supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline)
        run = repo.get_run(root.name)
        if fault == "cost":
            run[FIELD]["charged_seconds"] = 0
        elif fault == "upper":
            run[FIELD].update(verification_elapsed_seconds=6., charged_seconds=26., remaining_seconds=94.)
        else:
            run[supervision.SUCCESS]["verification"]["report"]["charged_seconds"] = 0
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["source", "rollback", "cancel", "cancel_after_write"])
def test_vector_seal_final_transaction_rechecks_and_rolls_back(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch)
    original = supervision.inspect_multi_retry_verification_cost
    if fault == "source":
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            repo.upsert_run({**repo.get_run("run"), "changed": True})
            return result
        monkeypatch.setattr(supervision, "inspect_multi_retry_verification_cost", changed)
    elif fault == "rollback":
        upsert = repo._upsert_run
        def fail(connection, value):
            upsert(connection, value)
            raise OSError("owned ledger rollback")
        monkeypatch.setattr(repo, "_upsert_run", fail)

    class Cancel:
        def raise_if_requested(self, point):
            expected = "tpe_retry_verification_before_commit" if fault == "cancel_after_write" else "tpe_retry_verification_seal"
            if fault.startswith("cancel") and point == expected:
                raise CancellationRequested("owned seal cancellation", point)

    files = _files(root)
    with pytest.raises((ValueError, OSError, CancellationRequested)):
        supervision.seal_multi_retry_verification_success(repo, request, order, owner.baseline, cancellation_token=Cancel())
    assert supervision.SUCCESS not in repo.get_run(root.name) and _files(root) == files


def test_vector_owner_rejects_scalar_and_rearmed_or_changed_ancestry(tmp_path):
    repo, order, request, root, owner = prepared(tmp_path)
    with pytest.raises(ValueError):
        supervision.TPERetryPreparationStopRecorder(repo, request, order, stage="verification")
    repo.upsert_run({**repo.get_run("run"), "changed": True})
    with pytest.raises(ValueError):
        owner.arm()
    assert not (root / "tpe-retry-verification-start.json").exists()
    fresh = supervision.MultiTPERetryVerificationStopRecorder(repo, request, order)
    fresh.arm()
    with pytest.raises(ValueError):
        fresh.arm()
    fresh.record(simulated_stop())
    with pytest.raises(ValueError):
        fresh.record(simulated_stop())
