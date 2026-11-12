"""Import accounting proofs: real authority/files, simulated numerical evidence."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_verification_cost import cost_fixture
from tests.service.test_tpe_supervision import simulated_stop


def import_fixture(tmp_path, monkeypatch, upper=7.):
    repo, order, request, root, verification, plan = cost_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_retry_verification_success(repo, request, order, verification.baseline)
    owner = supervision.TPERetryPreparationStopRecorder(repo, request, order, stage="preparation")
    owner.arm()
    numerical = ([{"candidate": "simulated"}], {"journal": "simulated"})
    monkeypatch.setattr(supervision, "_import_evidence", lambda *a, **k: copy.deepcopy(numerical))
    run = repo.get_run(root.name)
    run[FIELD] = {**run[FIELD], "phase": "prepared", "imports": copy.deepcopy(numerical[0]),
                  "inherited_journal": copy.deepcopy(numerical[1]), "preparation_elapsed_seconds": 2.,
                  "charged_seconds": entry["report"]["charged_seconds"] + 2.,
                  "remaining_seconds": entry["report"]["remaining_seconds"] - 2.}
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    stopped = simulated_stop()
    stopped["elapsed_seconds"] = upper
    owner.record(stopped)
    return repo, order, request, root, owner, entry, numerical, plan


@pytest.mark.parametrize("upper", [7., 150.])
def test_import_cost_replaces_only_import_time_without_writes(tmp_path, monkeypatch, upper):
    repo, order, request, root, owner, entry, _, _ = import_fixture(tmp_path, monkeypatch, upper)
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    report = supervision.inspect_retry_import_cost(repo, request, order, owner.baseline)
    assert report["charged_seconds"] == entry["report"]["charged_seconds"] + upper
    assert report["remaining_seconds"] == max(0., entry["report"]["remaining_seconds"] - upper)
    assert report["observed_seconds"] == 2. and report["supervised_seconds"] == upper
    assert report["reserved_epochs"] == 3 and report["time_budget_exhausted"] == (upper >= 95.)
    assert not report["recovery_authorized"] and not report["settlement_performed"]
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot


@pytest.mark.parametrize("fault", ["source", "child", "plan", "imports", "journal", "cost", "receipt",
                                    "upper", "phase", "cancel", "verification", "extra"])
def test_import_cost_rejects_unproven_success(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner, _, numerical, plan = import_fixture(tmp_path, monkeypatch,
                                                                         1. if fault == "upper" else 7.)
    token = CancellationToken()
    if fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] = 99
    elif fault in {"imports", "journal"}:
        (numerical[0][0] if fault == "imports" else numerical[1])["changed"] = True
    elif fault in {"cost", "phase", "extra"}:
        run = repo.get_run(root.name)
        key, value = {"cost": ("charged_seconds", 0.), "phase": ("phase", "executing"), "extra": ("extra", True)}[fault]
        run[FIELD][key] = value
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault in {"receipt", "verification"}:
        stage = "preparation" if fault == "receipt" else "verification"
        (root / f"tpe-retry-{stage}-exit.json").write_text("{}")
    elif fault == "cancel":
        token.request("cancel read-only import inspection")
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        supervision.inspect_retry_import_cost(repo, request, order, owner.baseline, cancellation_token=token)
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot


@pytest.mark.parametrize("phase", ["prepared", "preparation_failed"])
def test_frozen_verification_revalidates_actual_import_terminal_state(tmp_path, monkeypatch, phase):
    repo, order, request, root, _, entry, _, _ = import_fixture(tmp_path, monkeypatch)
    if phase == "preparation_failed":
        run = repo.get_run(root.name)
        run[FIELD].update(phase=phase, error_type="ValueError")
        del run[FIELD]["imports"], run[FIELD]["inherited_journal"]
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    assert supervision.load_retry_verification_budget(repo, request, order, entry["result"]) == entry["report"]
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot


def test_import_cost_rechecks_numerical_evidence_before_return(tmp_path, monkeypatch):
    repo, order, request, root, owner, _, numerical, _ = import_fixture(tmp_path, monkeypatch)
    calls = []

    def evidence(*args):
        calls.append(True)
        result = copy.deepcopy(numerical)
        if len(calls) > 1:
            result[1]["changed"] = True
        return result

    monkeypatch.setattr(supervision, "_import_evidence", evidence)
    before, snapshot = repo.get_run_with_order(root.name), _files(root)
    with pytest.raises(ValueError, match="changed during"):
        supervision.inspect_retry_import_cost(repo, request, order, owner.baseline)
    assert len(calls) == 2
    assert repo.get_run_with_order(root.name) == before and _files(root) == snapshot
