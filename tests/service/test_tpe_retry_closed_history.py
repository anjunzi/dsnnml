"""Closed lifecycle checks with simulated source numerics and execution bill."""

import hashlib
import json

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_retry_plan import plan_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_history import history_fixture


def closed_fixture(tmp_path, monkeypatch):
    repo, order, request, root, entry, plan = history_fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    effective = {**run[FIELD], "phase": "prepared"}
    run.update(status="failed", finished_at="2026-10-12T12:00:00+08:00", error="simulated owned exit",
               tpe_supervised_settlement={"prepared_sha256": hashlib.sha256(_bytes(effective)).hexdigest(),
                                          "settlement_performed": True, "recovery_authorized": False})
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    (root / "status.json").write_text(json.dumps(run))
    return repo, order, request, root, entry, plan


def test_closed_history_uses_actual_failed_repository_and_remains_read_only(tmp_path, monkeypatch):
    repo, order, request, root, entry, _ = closed_fixture(tmp_path, monkeypatch)
    original, states = supervision.plan_tpe_retry, []

    def observe(repository, *args, **kwargs):
        states.append((repository.get_run(root.name)["status"], kwargs.get("_historical")))
        return original(repository, *args, **kwargs)

    monkeypatch.setattr(supervision, "plan_tpe_retry", observe)
    before, files = repo.get_run(root.name), _files(root)
    history = supervision.inspect_retry_preparation_history(repo, request, order)
    assert states == [("failed", True), ("failed", True)]
    assert {**history["preparation"], "settlement_performed": True} == entry["report"]
    assert not history["current_model_verified"] and not history["recovery_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["finished_at", "error", "replica", "missing_replica", "bill", "bill_binding", "extra"])
def test_closed_history_requires_pinned_lifecycle_and_execution_bill(tmp_path, monkeypatch, fault):
    repo, order, request, root, _, _ = closed_fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    if fault in {"finished_at", "error"}:
        run[fault] = ""
    elif fault == "bill":
        del run["tpe_supervised_settlement"]
    elif fault == "bill_binding":
        run["tpe_supervised_settlement"]["prepared_sha256"] = "changed"
    elif fault == "extra":
        run["unapproved_close_change"] = True
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    if fault == "replica":
        (root / "status.json").write_text(json.dumps({**run, "status": "running"}))
    elif fault == "missing_replica":
        (root / "status.json").rename(root / "status.unavailable.json")
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises((ValueError, OSError)):
        supervision.inspect_retry_preparation_history(repo, request, order)
    assert repo.get_run(root.name) == before and _files(root) == files


def test_closed_history_rechecks_replica_during_observation(tmp_path, monkeypatch):
    repo, order, request, root, _, _ = closed_fixture(tmp_path, monkeypatch)
    before = repo.get_run(root.name)
    original = supervision._historical_import_evidence

    def changed(*args):
        result = original(*args)
        (root / "status.json").write_text(json.dumps({**before, "error": "changed during proof"}))
        return result

    monkeypatch.setattr(supervision, "_historical_import_evidence", changed)
    with pytest.raises(ValueError, match="lifecycle"):
        supervision.inspect_retry_preparation_history(repo, request, order)
    assert repo.get_run(root.name) == before


@pytest.mark.parametrize("mode", [0, 1, None, "true"])
def test_historical_plan_rejects_non_boolean_mode_before_access(mode):
    with pytest.raises(ValueError, match="must be boolean"):
        plan_tpe_retry(None, None, None, None, _historical=mode)
