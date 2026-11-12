"""Actual delivery lifecycle authority; numerical stage inspectors mocked."""

import copy
import json

import pytest

from dsnnml.service import tpe_delivery_failure as failure
from dsnnml.service.tpe_failure_completion import close_delivery_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


def fixture(tmp_path, monkeypatch, stage="export", phase="failed", recovery=False):
    repo, root = _setup(tmp_path)
    if recovery:
        repo.upsert_run({**repo.get_run(root.name), "status": "failed"})
        source = repo.get_run_with_order(root.name)
        proposal = child(source, "failure-recovery")
        repo.reserve_retry(source=source, initial_run=proposal)
        repo.upsert_run({**proposal, "status": "running"})
        root = tmp_path / proposal["job_id"]
        root.mkdir()
        (root / "order.json").write_text(json.dumps(source["order"]))
        (root / "status.json").write_text(json.dumps(repo.get_run(root.name)))
    report = {"phase": phase, "charged_seconds": 20., "remaining_seconds": 100., "reserved_epochs": 2,
              "settlement_performed": False}
    field = ("tpe_preparation_settlement" if stage in {"verification", "preparation"} else
             "tpe_recovery_export_settlement" if stage == "export" and recovery else
             "tpe_export_settlement" if stage == "export" else "tpe_publication_settlement")
    extra = {"tpe_delivery_recovery": {"phase": stage + "_failed" if stage in {"verification", "preparation"} else "failed"}} if recovery else {}
    if stage in {"verification", "preparation"}:
        report["stage"] = stage
        failure._paths(root, stage)[0].write_text("{}")
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), **extra, field: {**report, "settlement_performed": True}})
    for name in ("inspect_export_settlement", "inspect_interrupted_export", "inspect_uncommitted_export",
                 "inspect_publication_settlement", "inspect_recovery_export_settlement",
                 "inspect_delivery_preparation_settlement", "inspect_closed_delivery_preparation"):
        monkeypatch.setattr(failure, name, lambda *a, **k: copy.deepcopy(report))
    return repo, root, field, report


@pytest.mark.parametrize("recovery", [False, True])
@pytest.mark.parametrize("stage,phase", [("export", phase) for phase in ("failed", "canceled", "interrupted", "commit_uncertain")]
    + [("publication", phase) for phase in ("failed", "canceled", "interrupted", "commit_uncertain")])
def test_proof_and_shared_close_preserve_budget(tmp_path, monkeypatch, stage, phase, recovery):
    repo, root, field, _ = fixture(tmp_path, monkeypatch, stage, phase, recovery)
    before, files = repo.get_run(root.name), _files(root)
    proof = failure.inspect_delivery_failure(repo, tmp_path, root.name)
    assert proof["stage"] == stage and proof["bill_field"] == field and not proof["closure_authorized"]
    assert repo.get_run(root.name) == before and _files(root) == files
    if phase == "canceled":
        with pytest.raises(ValueError, match="canceled lifecycle"):
            close_delivery_failure(repo, tmp_path, root.name, error="owned failure")
    else:
        final, reused = close_delivery_failure(repo, tmp_path, root.name, error="owned failure")
        assert not reused and final["status"] == "failed"
        assert failure.inspect_closed_delivery_failure(repo, tmp_path, root.name)["bill_sha256"] == proof["bill_sha256"]
        snapshot = _files(root)
        assert close_delivery_failure(repo, tmp_path, root.name, error="owned failure") == (final, True)
        assert _files(root) == snapshot


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("phase", ["failed", "interrupted"])
def test_recovery_preparation_failure_uses_its_own_bill(tmp_path, monkeypatch, stage, phase):
    repo, root, field, _ = fixture(tmp_path, monkeypatch, stage, phase, recovery=True)
    proof = failure.inspect_delivery_failure(repo, tmp_path, root.name)
    assert proof["stage"] == stage and proof["bill_field"] == field
    final, reused = close_delivery_failure(repo, tmp_path, root.name, error="owned preparation failure")
    assert not reused and final["status"] == "failed"
    assert failure.inspect_closed_delivery_failure(repo, tmp_path, root.name)["bill_sha256"] == proof["bill_sha256"]


@pytest.mark.parametrize("fault", ["missing", "unsettled", "success", "publication_unsettled", "cost", "replica", "race", "recovery"])
def test_delivery_failure_cannot_downgrade_later_stage_or_unproven_bill(tmp_path, monkeypatch, fault):
    repo, root, field, report = fixture(tmp_path, monkeypatch)
    run = repo.get_run(root.name)
    if fault == "missing":
        del run[field]
    elif fault == "unsettled":
        run[field]["settlement_performed"] = False
    elif fault == "success":
        run[field]["phase"] = "exported"
    elif fault == "publication_unsettled":
        run["tpe_publication"] = {"phase": "publishing"}
    elif fault == "cost":
        report["charged_seconds"] += 1
    elif fault == "replica":
        (root / "status.json").write_text("{}")
    elif fault == "recovery":
        run["tpe_delivery_recovery"] = {}
    else:
        def raced(*args, **kwargs):
            repo.upsert_run({**repo.get_run(root.name), "changed": True})
            return copy.deepcopy(report)
        monkeypatch.setattr(failure, "inspect_export_settlement", raced)
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    with pytest.raises(ValueError):
        failure.inspect_delivery_failure(repo, tmp_path, root.name)
