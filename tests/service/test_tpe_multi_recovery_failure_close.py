"""Recovery lifecycle proofs with explicit mocked stage evidence, not CPU recovery."""

import copy

import pytest

from dsnnml.service import tpe_delivery_failure as failure
from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


@pytest.mark.parametrize("stage", ["export", "publication"])
@pytest.mark.parametrize("phase", ["failed", "canceled", "interrupted", "commit_uncertain"])
def test_multi_recovery_failure_closes_with_latest_vector_bill(tmp_path, monkeypatch, stage, phase):
    repo, _, source = _source(tmp_path)
    proposal = child(source, "closed-recovery")
    repo.reserve_retry(source=source, initial_run=proposal)
    root = tmp_path / proposal["job_id"]
    _status(repo, root, proposal, "running")
    report = dict(phase=phase, charged_seconds=30., remaining_seconds=90.,
                  reserved_epochs=2, settlement_performed=False)
    field = "tpe_recovery_export_settlement" if stage == "export" else "tpe_publication_settlement"
    state = {"phase": "exported" if stage == "publication" else phase,
             "source_run_id": "run", "child_run_id": root.name}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_delivery_recovery": state,
                                     field: {**report, "settlement_performed": True}})
    seen = []

    def inspect(*args, **kwargs):
        seen.append(kwargs.get("mode"))
        return copy.deepcopy(report)
    monkeypatch.setattr(failure, "inspect_multi_publication_settlement", inspect)
    monkeypatch.setattr(failure, "inspect_multi_recovery_export_settlement", inspect, raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("scalar recovery bill reader")
    monkeypatch.setattr(failure, "inspect_recovery_export_settlement", forbidden)
    canceled = phase == "canceled"
    proof = failure.inspect_multi_delivery_failure(repo, tmp_path, root.name, canceled=canceled)
    assert not proof["closure_authorized"] and proof["bill_field"] == field
    final, reused = close_multi_delivery_failure(repo, tmp_path, root.name,
                                                error="owned recovery stop", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    assert final[field] == {**report, "settlement_performed": True}
    files = _files(tmp_path)
    assert close_multi_delivery_failure(repo, tmp_path, root.name,
        error="owned recovery stop", canceled=canceled) == (final, True)
    assert _files(tmp_path) == files and repo.get_run_with_order("run") == source
    assert seen
