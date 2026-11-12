"""Closed vector provenance with simulated numerics; no fabricated live view."""

import hashlib
import json

import pytest

from dsnnml.service import tpe_delivery_audit as audit
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_history import history_fixture


def closed_fixture(tmp_path, monkeypatch):
    repo, order, request, root, entry, plan = history_fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    effective = {**run[FIELD], "phase": "prepared"}
    run.update(status="failed", finished_at="2026-10-23T12:00:00+08:00", error="owned synthetic close",
               tpe_supervised_settlement={"prepared_sha256": hashlib.sha256(_bytes(effective)).hexdigest(),
                                          "settlement_performed": True, "recovery_authorized": False})
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    (root / "status.json").write_text(json.dumps(run))
    return repo, order, request, root, entry, plan


def test_vector_closed_history_observes_actual_failed_authority(tmp_path, monkeypatch):
    repo, order, request, root, entry, _ = closed_fixture(tmp_path, monkeypatch)
    original, states = supervision.plan_multi_tpe_retry, []
    def plan(repository, *args, **kwargs):
        states.append((repository.get_run(root.name)["status"], kwargs.get("_historical")))
        return original(repository, *args, **kwargs)
    monkeypatch.setattr(supervision, "plan_multi_tpe_retry", plan)
    before, files = repo.get_run(root.name), _files(root)
    result = supervision.inspect_multi_retry_preparation_history(repo, request, order)
    assert states == [("failed", True), ("failed", True)]
    assert {**result["preparation"], "settlement_performed": True} == entry["report"]
    assert not result["current_model_verified"] and not result["recovery_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["finished_at", "error", "replica", "bill", "bill_binding", "extra"])
def test_vector_closed_history_requires_exact_lifecycle_and_bill(tmp_path, monkeypatch, fault):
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
    else:
        (root / "status.json").write_text(json.dumps({**run, "status": "running"}))
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_multi_retry_preparation_history(repo, request, order)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("mode", [0, 1, None, "true"])
def test_vector_historical_mode_rejects_non_boolean_before_access(mode):
    with pytest.raises(ValueError, match="must be boolean"):
        plan_multi_tpe_retry(None, None, None, None, _historical=mode)


def test_vector_plan_reuse_separates_live_and_historical_modes(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(audit, "_snapshot", lambda *a, **k: {"all_bytes": "stable"})
    @audit.reuse_multi_training_plan
    def reader(*args, **kwargs):
        calls.append(kwargs["_historical"])
        return {"historical": kwargs["_historical"], "recovery_authorized": False}
    repo = object()
    @audit.audit_scope
    def operation():
        for _ in range(2):
            for historical in (False, True):
                assert reader(repo, tmp_path, "root", "child", _historical=historical)["historical"] is historical
    operation()
    assert calls == [False, True] and audit._CURRENT.get() is None
    reader(repo, tmp_path, "root", "child")
    assert calls == [False, True, False]
