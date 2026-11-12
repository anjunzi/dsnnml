"""Vector import owner bills and seals; numerical contents simulated here."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_preparation import prepare_multi_tpe_retry_dispatch
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_verification import cost_fixture
from tests.service.test_tpe_supervision import simulated_stop


def import_fixture(tmp_path, monkeypatch, upper=7.):
    repo, order, request, root, verification, plan = cost_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_multi_retry_verification_success(repo, request, order, verification.baseline)
    owner = supervision.MultiTPERetryPreparationStopRecorder(repo, request, order, stage="preparation")
    owner.arm()
    numerical = ([{"candidate": "synthetic-vector"}], {"journal": "synthetic-vector"})
    monkeypatch.setattr(supervision, "_import_evidence", lambda *a, **k: copy.deepcopy(numerical))
    run = repo.get_run(root.name)
    run[FIELD] = {**run[FIELD], "phase": "prepared", "imports": copy.deepcopy(numerical[0]),
                  "inherited_journal": copy.deepcopy(numerical[1]), "preparation_elapsed_seconds": 2.,
                  "charged_seconds": entry["report"]["charged_seconds"] + 2.,
                  "remaining_seconds": entry["report"]["remaining_seconds"] - 2.}
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    stop = simulated_stop()
    stop["elapsed_seconds"] = upper
    owner.record(stop)
    return repo, order, request, root, owner, entry, numerical, plan


@pytest.mark.parametrize("upper", [7., 150.])
def test_vector_import_cost_and_seal_are_cumulative_and_protected(tmp_path, monkeypatch, upper):
    repo, order, request, root, owner, verification, _, _ = import_fixture(tmp_path, monkeypatch, upper)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_retry_import_cost(repo, request, order, owner.baseline)
    report = supervision.inspect_multi_retry_import_cost(repo, request, order, owner.baseline)
    assert report["charged_seconds"] == verification["report"]["charged_seconds"] + upper
    assert report["remaining_seconds"] == max(0., verification["report"]["remaining_seconds"] - upper)
    assert report["reserved_epochs"] == 3 and not report["recovery_authorized"]
    assert not report["settlement_performed"] and repo.get_run(root.name) == before
    entry, reused = supervision.seal_multi_retry_import_success(repo, request, order, owner.baseline)
    assert not reused and not entry["dispatch_authorized"] and entry["result"] == before[FIELD]
    assert entry["report"] == {**report, "settlement_performed": True}
    assert supervision.seal_multi_retry_import_success(repo, request, order, owner.baseline) == (entry, True)
    repo.upsert_run({**before, supervision.SUCCESS: {"forged": True}})
    assert repo.get_run(root.name)[supervision.SUCCESS] == {"verification": verification, "preparation": entry}
    assert repo.get_run(root.name)[FIELD] == before[FIELD] and _files(root) == files


@pytest.mark.parametrize("fault", ["source", "plan", "imports", "journal", "cost", "receipt", "upper", "ledger"])
def test_vector_import_seal_rejects_changed_evidence(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _, numerical, plan = import_fixture(tmp_path, monkeypatch, 1. if fault == "upper" else 7.)
    if fault == "source":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] += 1
    elif fault in {"imports", "journal"}:
        (numerical[0][0] if fault == "imports" else numerical[1])["changed"] = True
    elif fault == "receipt":
        (root / "tpe-retry-preparation-exit.json").write_text("{}")
    elif fault in {"cost", "ledger"}:
        if fault == "ledger":
            supervision.seal_multi_retry_import_success(repo, request, order, owner.baseline)
        run = repo.get_run(root.name)
        if fault == "cost":
            run[FIELD]["charged_seconds"] = 0
        else:
            run[supervision.SUCCESS]["preparation"]["report"]["charged_seconds"] = 0
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.seal_multi_retry_import_success(repo, request, order, owner.baseline)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["source", "rollback", "cancel_after_write"])
def test_vector_import_seal_rechecks_transaction_authority(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _, _, _ = import_fixture(tmp_path, monkeypatch)
    if fault == "source":
        inspector = supervision.inspect_multi_retry_import_cost
        def changed(*args, **kwargs):
            report = inspector(*args, **kwargs)
            repo.upsert_run({**repo.get_run("run"), "changed": True})
            return report
        monkeypatch.setattr(supervision, "inspect_multi_retry_import_cost", changed)
    elif fault == "rollback":
        upsert = repo._upsert_run
        def fail(connection, run):
            upsert(connection, run)
            raise OSError("owned import ledger rollback")
        monkeypatch.setattr(repo, "_upsert_run", fail)

    class Cancel:
        def raise_if_requested(self, point):
            if fault == "cancel_after_write" and point == "tpe_retry_import_before_commit":
                raise CancellationRequested("owned import cancellation", point)

    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises((ValueError, OSError, CancellationRequested)):
        supervision.seal_multi_retry_import_success(repo, request, order, owner.baseline, cancellation_token=Cancel())
    assert repo.get_run(root.name) == before and _files(root) == files


def test_vector_import_rejects_unsealed_verification_before_claim(tmp_path, monkeypatch):
    repo, order, request, root, owner, _ = cost_fixture(tmp_path, monkeypatch)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        prepare_multi_tpe_retry_dispatch(repo, tmp_path, "run", root.name)
    with pytest.raises(ValueError):
        supervision.MultiTPERetryPreparationStopRecorder(repo, request, order, stage="preparation")
    assert repo.get_run(root.name) == before and _files(root) == files
