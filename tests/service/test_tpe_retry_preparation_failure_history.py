"""Actual failed Run history: real repository/replica, simulated numeric leaves."""

import json

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as supervision
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_failure import setup


def closed(tmp_path, monkeypatch, stage, mode):
    repo, order, request, root, owner, plan = setup(tmp_path, monkeypatch, stage, mode)
    bill, _ = supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)
    repo.upsert_run({**repo.get_run(root.name), "status": "failed", "finished_at": "2026-10-12T18:00:00+08:00",
                     "error": "owned preparation failure"})
    (root / "status.json").write_text(json.dumps(repo.get_run(root.name)))
    return repo, order, request, root, owner, bill, plan


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["unclaimed", "interrupted", "failed"])
def test_closed_preparation_history_preserves_bill_and_real_failed_state(tmp_path, monkeypatch, stage, mode):
    repo, order, request, root, owner, bill, _ = closed(tmp_path, monkeypatch, stage, mode)
    before, files = repo.get_run(root.name), _files(root)
    original_plan = supervision.plan_tpe_retry
    calls = []

    def plan(repository, *args, **kwargs):
        assert repository is repo and repo.get_run(root.name)["status"] == "failed"
        assert kwargs["_historical"] is True
        calls.append(True)
        return original_plan(repository, *args, **kwargs)

    monkeypatch.setattr(supervision, "plan_tpe_retry", plan)
    report = supervision.inspect_closed_retry_preparation_failure(repo, request, order)
    assert {**report, "settlement_performed": True} == bill and len(calls) == 2
    assert not report["recovery_authorized"] and not report["import_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files
    with pytest.raises(ValueError):
        supervision.settle_retry_preparation_failure(repo, request, order, owner.baseline, stage=stage, mode=mode)


@pytest.mark.parametrize("fault", ["finished_at", "error", "replica", "bill", "binding", "cost", "extra", "source", "verification"])
def test_closed_preparation_requires_complete_lifecycle_and_original_ledger(tmp_path, monkeypatch, fault):
    repo, order, request, root, _, _, _ = closed(tmp_path, monkeypatch, "preparation", "failed")
    run = repo.get_run(root.name)
    if fault in {"finished_at", "error"}:
        run[fault] = ""
    elif fault == "bill":
        del run[supervision.SETTLEMENT]
    elif fault == "binding":
        run[supervision.SETTLEMENT]["baseline_sha256"] = "bad"
    elif fault == "cost":
        run[supervision.SETTLEMENT]["charged_seconds"] = 0.
    elif fault == "extra":
        run["unrelated_change"] = True
    elif fault == "verification":
        run[supervision.SUCCESS]["verification"]["report"]["charged_seconds"] = 0.
    elif fault == "source":
        repo.upsert_run({**repo.get_run("run"), "source_changed": True})
    else:
        (root / "status.json").write_text("{}")
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_closed_retry_preparation_failure(repo, request, order)
    assert repo.get_run(root.name) == before and _files(root) == files


def test_closed_preparation_detects_replica_bytes_changed_during_proof(tmp_path, monkeypatch):
    repo, order, request, root, _, _, _ = closed(tmp_path, monkeypatch, "verification", "failed")
    original = supervision.plan_tpe_retry
    calls = []

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        if len(calls) == 1:
            path = root / "status.json"
            path.write_bytes(path.read_bytes() + b" ")
        return result

    monkeypatch.setattr(supervision, "plan_tpe_retry", changed)
    before = repo.get_run(root.name)
    with pytest.raises(ValueError, match="evidence changed"):
        supervision.inspect_closed_retry_preparation_failure(repo, request, order)
    assert repo.get_run(root.name) == before


@pytest.mark.parametrize("flag", [None, 0, 1, "true"])
def test_historical_flag_must_be_boolean(flag):
    with pytest.raises(ValueError, match="boolean"):
        supervision.inspect_retry_preparation_failure(None, None, None, None, stage="verification", mode="failed", _historical=flag)
