"""Actual authority/bindings with simulated numerical source and journal evidence."""

import hashlib
import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_import_cost import import_fixture


def history_fixture(tmp_path, monkeypatch):
    repo, order, request, root, owner, _, _, plan = import_fixture(tmp_path, monkeypatch)
    entry, _ = supervision.seal_retry_import_success(repo, request, order, owner.baseline)
    run = repo.get_run(root.name)
    retry = TPERetryStopRecorder(repo, request, order, run[FIELD])
    retry.arm()  # Simulated owner: this suite does not prove real process ownership.
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: {**retry.prepared, "phase": "executing"}})
    monkeypatch.setattr(supervision, "_historical_import_evidence", lambda *a: "simulated-current-journal")
    return repo, order, request, root, entry, plan


def test_preparation_history_is_read_only_and_does_not_approve_current_model(tmp_path, monkeypatch):
    repo, order, request, root, entry, _ = history_fixture(tmp_path, monkeypatch)
    before, files = repo.get_run(root.name), _files(root)
    report = supervision.inspect_retry_preparation_history(repo, request, order)
    assert {**report["preparation"], "settlement_performed": True} == entry["report"]
    assert not report["current_model_verified"] and not report["recovery_authorized"] and not report["settlement_performed"]
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["source", "child", "phase", "closed", "plan", "missing", "cost",
                                    "prepared", "snapshot", "intent", "verification", "import_stop", "cancel"])
def test_preparation_history_rejects_unproven_or_changed_records(tmp_path, monkeypatch, fault):
    repo, order, request, root, _, plan = history_fixture(tmp_path, monkeypatch)
    token = CancellationToken()
    if fault in {"source", "child"}:
        identifier = "run" if fault == "source" else root.name
        repo.upsert_run({**repo.get_run(identifier), "changed": True})
    elif fault == "plan":
        plan["planned_reserved_epochs"] = 99
    elif fault in {"phase", "closed", "missing", "cost", "prepared"}:
        run = repo.get_run(root.name)
        if fault == "phase":
            run[FIELD]["phase"] = "prepared"
        elif fault == "closed":
            run["status"] = "failed"
        elif fault == "missing":
            del run[supervision.SUCCESS]
        else:
            section = "report" if fault == "cost" else "result"
            run[supervision.SUCCESS]["preparation"][section]["charged_seconds"] = 0.
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    elif fault in {"snapshot", "intent", "verification", "import_stop"}:
        name = {"snapshot": "prepared", "intent": "supervision-start", "verification": "verification-exit",
                "import_stop": "preparation-exit"}[fault]
        (root / f"tpe-retry-{name}.json").write_text("{}")
    else:
        token.request("cancel history proof")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(CancellationRequested if fault == "cancel" else ValueError):
        supervision.inspect_retry_preparation_history(repo, request, order, cancellation_token=token)
    assert repo.get_run(root.name) == before and _files(root) == files


def test_preparation_history_rejects_journal_changes_during_inspection(tmp_path, monkeypatch):
    repo, order, request, root, _, _ = history_fixture(tmp_path, monkeypatch)
    calls = []

    def changed(*args):
        calls.append(True)
        return str(len(calls))

    monkeypatch.setattr(supervision, "_historical_import_evidence", changed)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError, match="changed during"):
        supervision.inspect_retry_preparation_history(repo, request, order)
    assert len(calls) == 2
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("delivery,fault", [(None, None), ("tpe_delivery_reservation", None),
    ("tpe_export_settlement", None), ("tpe_publication", None), ("tpe_publication_settlement", None),
    *[("tpe_delivery_reservation", fault) for fault in (
        "missing", "phase", "unsettled", "authorized", "child", "source", "digest", "unknown")]])
def test_completed_history_can_coexist_with_unapproved_delivery_claim(tmp_path, monkeypatch, delivery, fault):
    repo, order, request, root, _, _ = history_fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    prepared = json.loads((root / "tpe-retry-prepared.json").read_text())
    terminal = {"version": "tpe-retry-terminal-v1", "phase": "trials_completed",
                "child_run_id": root.name, "source_run_id": run["source_job_id"]}
    (root / "tpe").mkdir(exist_ok=True)
    (root / "tpe/retry-terminal.json").write_text(json.dumps(terminal))
    run[FIELD] = {**prepared, **terminal}
    run["tpe_supervised_settlement"] = {**terminal, "settlement_performed": True, "recovery_authorized": False,
                                         "prepared_sha256": hashlib.sha256(_bytes(prepared)).hexdigest()}
    if delivery:
        run[delivery] = {"unapproved_test_marker": True}
    if fault == "missing":
        del run["tpe_supervised_settlement"]
    elif fault == "unknown":
        run["tpe_unknown_future_permission"] = True
    elif fault:
        key, value = {"phase": ("phase", "failed"), "unsettled": ("settlement_performed", False),
                      "authorized": ("recovery_authorized", True), "child": ("child_run_id", "other"),
                      "source": ("source_run_id", "other"), "digest": ("prepared_sha256", "wrong")}[fault]
        run["tpe_supervised_settlement"][key] = value
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(root)
    if fault:
        with pytest.raises(ValueError):
            supervision.inspect_retry_preparation_history(repo, request, order)
    else:
        report = supervision.inspect_retry_preparation_history(repo, request, order)
        assert not report["current_model_verified"] and not report["recovery_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files
