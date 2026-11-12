"""Unclaimed worker accounting with real SQLite/receipts, simulated numerics."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.tpe_retry_execution import execute_prepared_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_import_cost import import_fixture
from tests.service.test_tpe_supervision import simulated_stop


def setup(tmp_path, monkeypatch, upper=3.):
    repo, order, request, root, import_owner, _, numerical, _ = import_fixture(tmp_path, monkeypatch)
    preparation.seal_retry_import_success(repo, request, order, import_owner.baseline)
    original = repo.get_run(root.name)[FIELD]
    owner = supervision.TPERetryStopRecorder(repo, request, order, original)
    owner.arm()
    stop = simulated_stop()
    stop["elapsed_seconds"] = upper
    stop["tree"]["exitcode"] = 1
    owner.record(stop)
    monkeypatch.setattr(preparation, "_historical_import_evidence", lambda *args: "simulated-journal")
    return repo, order, request, root, owner.prepared, numerical


@pytest.mark.parametrize("upper", [3., 150.])
def test_unclaimed_stop_is_charged_once_and_cannot_be_relaunched(tmp_path, monkeypatch, upper):
    repo, order, request, root, ready, _ = setup(tmp_path, monkeypatch, upper)
    before, files = repo.get_run(root.name), _files(root)
    report = supervision.inspect_preclaim_retry(repo, request, order, ready)
    assert report["charged_seconds"] == ready["charged_seconds"] + upper
    assert report["remaining_seconds"] == max(0., ready["remaining_seconds"] - upper)
    assert report["reserved_epochs"] == ready["reserved_epochs"]
    assert report["phase"] == "preclaim_stopped" and not report["training_claimed"]
    assert not report["settlement_performed"] and not report["recovery_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files
    # A stopped attempt is fenced even before its bill is committed.
    with pytest.raises(ValueError, match="stopped owner"):
        execute_prepared_tpe_retry(repo, tmp_path, "run", root.name)
    saved, replayed = supervision.settle_retry_supervision(repo, request, order, ready, preclaim=True)
    assert not replayed and saved == {**report, "settlement_performed": True}
    assert supervision.settle_retry_supervision(repo, request, order, ready, preclaim=True) == (saved, True)
    repo.upsert_run(before)
    assert repo.get_run(root.name)["tpe_supervised_settlement"] == saved
    assert repo.get_run(root.name)[FIELD] == before[FIELD] and _files(root) == files
    with pytest.raises(ValueError):
        execute_prepared_tpe_retry(repo, tmp_path, "run", root.name)
    with pytest.raises(ValueError):
        supervision.TPERetryStopRecorder(repo, request, order, before[FIELD])


@pytest.mark.parametrize("fault", ["start", "terminal", "phase", "source", "child", "receipt", "numeric", "cancel"])
def test_preclaim_inspector_rejects_uncertain_or_changed_evidence(tmp_path, monkeypatch, fault):
    repo, order, request, root, ready, numerical = setup(tmp_path, monkeypatch)
    token = CancellationToken()
    if fault in {"start", "terminal"}:
        (root / "tpe").mkdir(exist_ok=True)
        (root / "tpe" / f"retry-{fault}.json").write_text("{}")
    elif fault == "phase":
        run = repo.get_run(root.name)
        run[FIELD]["phase"] = "executing"
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault == "receipt":
        (root / "tpe-retry-supervised-exit.json").write_text("{}")
    elif fault == "numeric":
        numerical[0][0]["changed"] = True
    else:
        token.request("cancel preclaim inspection")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        supervision.settle_retry_supervision(repo, request, order, ready, preclaim=True, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files


def test_preclaim_bill_still_pins_source_after_proof(tmp_path, monkeypatch):
    repo, order, request, root, ready, _ = setup(tmp_path, monkeypatch)
    inspect = supervision.inspect_preclaim_retry

    def changed(*args, **kwargs):
        report = inspect(*args, **kwargs)
        repo.upsert_run({**repo.get_run("run"), "changed_after_proof": True})
        return report

    monkeypatch.setattr(supervision, "inspect_preclaim_retry", changed)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.settle_retry_supervision(repo, request, order, ready, preclaim=True)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("flags", [{"preclaim": 1}, {"preclaim": True, "interrupted": True},
                                   {"preclaim": True, "uncommitted": True}])
def test_preclaim_modes_are_boolean_and_exclusive(flags):
    with pytest.raises(ValueError, match="mutually exclusive"):
        supervision.settle_retry_supervision(None, None, None, None, **flags)


@pytest.mark.parametrize("upper", [3., 150.])
def test_claimed_without_start_requires_intact_imports_and_charges_stop(tmp_path, monkeypatch, upper):
    repo, order, request, root, ready, _ = setup(tmp_path, monkeypatch, upper)
    run = repo.get_run(root.name)
    run[FIELD] = {**ready, "phase": "executing"}
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    files = _files(root)
    bill, reused = supervision.settle_retry_supervision(repo, request, order, ready, interrupted=True)
    assert not reused and bill["phase"] == "claimed_unstarted" and bill["training_claimed"]
    assert bill["charged_seconds"] == ready["charged_seconds"] + upper
    assert bill["remaining_seconds"] == max(0., ready["remaining_seconds"] - upper)
    assert bill["reserved_epochs"] == ready["reserved_epochs"] and not bill["recovery_authorized"]
    assert supervision.settle_retry_supervision(repo, request, order, ready, interrupted=True) == (bill, True)
    assert repo.get_run(root.name)[FIELD] == run[FIELD] and _files(root) == files


@pytest.mark.parametrize("fault", ["numeric", "terminal", "prepared", "source"])
def test_missing_start_never_waives_numerics_or_claim_authority(tmp_path, monkeypatch, fault):
    repo, order, request, root, ready, numerical = setup(tmp_path, monkeypatch)
    if fault != "prepared":
        run = repo.get_run(root.name)
        run[FIELD] = {**ready, "phase": "executing"}
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    if fault == "numeric":
        numerical[0][0]["changed"] = True
    elif fault == "terminal":
        (root / "tpe").mkdir(exist_ok=True)
        (root / "tpe" / "retry-terminal.json").write_text("{}")
    elif fault == "source":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.settle_retry_supervision(repo, request, order, ready, interrupted=True)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["numeric", "source", "cancel"])
def test_unstarted_terminal_checks_imports_and_authority_before_acceptance(tmp_path, monkeypatch, fault):
    repo, order, request, root, ready, numerical = setup(tmp_path, monkeypatch)
    # This fixture simulates numeric identity; rejection must occur before any
    # journal read. Returning None makes an unexpected read fail this test.
    monkeypatch.setattr(supervision, "TPEProposalJournal", lambda *args: None)
    run = repo.get_run(root.name)
    run[FIELD] = {**ready, "phase": "executing"}
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    (root / "tpe").mkdir(exist_ok=True)
    (root / "tpe/retry-terminal.json").write_text("{}")
    token = CancellationToken()
    if fault == "numeric":
        numerical[0][0]["changed"] = True
    elif fault == "source":
        repo.upsert_run({**repo.get_run("run"), "changed": True})
    else:
        token.request("cancel unstarted terminal proof")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError,
                       match="changed numerical imports" if fault == "numeric" else None):
        supervision.settle_retry_supervision(repo, request, order, ready, uncommitted=True, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files
