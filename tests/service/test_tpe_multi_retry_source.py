"""Vector closed-source dispatch and fail-closed cumulative bill guards."""

import copy

import pytest

from dsnnml.service import tpe_retry_supervision as supervision
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


def fixture(tmp_path, monkeypatch, phase):
    repo, _, source = _source(tmp_path)
    run = child(source, "source-dispatch")
    repo.reserve_retry(source=source, initial_run=run)
    root = tmp_path / run["job_id"]
    _status(repo, root, run, "failed")
    report = dict(phase=phase, identity="test-identity", charged_seconds=51., remaining_seconds=69.,
                  reserved_epochs=4, settlement_performed=False, recovery_authorized=False)
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name),
            "tpe_supervised_settlement": {**report, "settlement_performed": True}})
    monkeypatch.setattr(supervision, "load_multi_retry_prepared", lambda *a: {"test": "prepared"})
    monkeypatch.setattr(supervision, "load_retry_prepared", lambda *a: pytest.fail("scalar loader used"))
    return repo, root, report


@pytest.mark.parametrize("phase,reader", [
    ("failed", "inspect_multi_retry_settlement"), ("interrupted", "inspect_multi_interrupted_retry"),
    ("commit_uncertain", "inspect_multi_uncommitted_retry"), ("preclaim_stopped", "inspect_multi_preclaim_retry"),
    ("claimed_unstarted", "inspect_multi_interrupted_retry")])
def test_vector_source_preserves_direct_cumulative_cost_and_uses_phase_reader(tmp_path, monkeypatch, phase, reader):
    repo, root, report = fixture(tmp_path, monkeypatch, phase)
    calls = []
    def inspect(repository, request, order, prepared, **kwargs):
        calls.append((repository.get_run(root.name)["status"], request.runtime.run_id, prepared))
        return copy.deepcopy(report)
    for name in ("inspect_multi_retry_settlement", "inspect_multi_interrupted_retry",
                 "inspect_multi_uncommitted_retry", "inspect_multi_preclaim_retry"):
        monkeypatch.setattr(supervision, name, lambda *a, **k: pytest.fail("wrong phase reader"))
    monkeypatch.setattr(supervision, reader, inspect)
    before, files = repo.get_run(root.name), _files(tmp_path)
    result = supervision.inspect_closed_multi_retry_source(repo, root, root.name, "test-identity")
    assert calls == [("failed", root.name, {"test": "prepared"})]
    assert result["source_kind"] == "supervised_retry" and result["source_terminal_phase"] == phase
    assert result["charged_seconds"] == 51. and result["reserved_epochs"] == 4
    assert not result["recovery_authorized"] and not result["settlement_performed"]
    assert repo.get_run(root.name) == before and _files(tmp_path) == files


@pytest.mark.parametrize("fault", ["missing", "identity", "settlement_performed", "recovery_authorized",
                                  "contract", "preparation", "canceled", "trials_completed"])
def test_vector_source_rejects_unproved_or_wrong_lifecycle_bill(tmp_path, monkeypatch, fault):
    repo, root, _ = fixture(tmp_path, monkeypatch, "failed")
    run = repo.get_run(root.name)
    bill = run["tpe_supervised_settlement"]
    if fault == "missing":
        del run["tpe_supervised_settlement"]
    elif fault == "contract":
        run["internal_execution_contract"] = "wrong-contract"
    elif fault == "preparation":
        run["tpe_retry_preparation_settlement"] = {}
    elif fault in {"canceled", "trials_completed"}:
        bill["phase"] = fault
    else:
        bill[fault] = "invalid"
    with repo._connect() as connection:
        repo._upsert_run(connection, run)
    before, files = repo.get_run(root.name), _files(tmp_path)
    with pytest.raises(ValueError):
        supervision.inspect_closed_multi_retry_source(repo, root, root.name, "test-identity")
    assert repo.get_run(root.name) == before and _files(tmp_path) == files


def test_vector_source_rechecks_authority_after_proof(tmp_path, monkeypatch):
    repo, root, report = fixture(tmp_path, monkeypatch, "failed")
    def change(*args, **kwargs):
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(root.name), "error": "changed during proof"})
        return report
    monkeypatch.setattr(supervision, "inspect_multi_retry_settlement", change)
    with pytest.raises(ValueError, match="changed during inspection"):
        supervision.inspect_closed_multi_retry_source(repo, root, root.name, "test-identity")
