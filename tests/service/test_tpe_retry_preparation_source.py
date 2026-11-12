"""Proven ancestor selection: real lineage/closed bills, simulated numeric leaves."""

import copy

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as supervision
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_preparation_failure_history import closed


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_preparation_source_keeps_direct_parent_cost_and_numeric_ancestor(tmp_path, monkeypatch, stage):
    repo, order, _, root, _, bill, _ = closed(tmp_path, monkeypatch, stage, "failed")
    prior = {"identity": "simulated", "charged_seconds": 20., "remaining_seconds": 100., "reserved_epochs": 2,
             "journal_sha256": "original-journal", "phase": "failed", "remaining_epochs": 9999,
             "epoch_budget_fully_reserved": True}
    monkeypatch.setattr("dsnnml.service.tpe_supervision.inspect_stopped_tpe_retry", lambda *a, **k: copy.deepcopy(prior))
    before, files = repo.get_run(root.name), _files(root)
    evidence = supervision.inspect_closed_retry_preparation_source(repo, root, root.name, "simulated")
    assert evidence["source_run_id"] == root.name and evidence["checkpoint_source_run_id"] == "run"
    assert evidence["journal_sha256"] == prior["journal_sha256"]
    assert evidence["charged_seconds"] == bill["charged_seconds"] and evidence["reserved_epochs"] == bill["reserved_epochs"]
    assert evidence["remaining_seconds"] == bill["remaining_seconds"] and not evidence["recovery_authorized"]
    assert evidence["source_kind"] == "supervised_retry_preparation"
    from dsnnml.service.tpe_order_contract import prepare_tpe_order

    limit = prepare_tpe_order(order, root, root.name)["max_reserved_epochs"]
    assert evidence["remaining_epochs"] == limit - bill["reserved_epochs"]
    assert evidence["epoch_budget_fully_reserved"] == (bill["reserved_epochs"] == limit)
    assert repo.get_run(root.name) == before and _files(root) == files


@pytest.mark.parametrize("fault", ["identity", "origin", "charged", "remaining", "epochs", "race"])
def test_preparation_source_rejects_ambiguous_ancestor_or_budget(tmp_path, monkeypatch, fault):
    repo, _, _, root, _, _, _ = closed(tmp_path, monkeypatch, "preparation", "failed")
    prior = {"identity": "simulated", "charged_seconds": 20., "remaining_seconds": 100., "reserved_epochs": 2}
    if fault != "race":
        key, value = {"identity": ("identity", "other"), "origin": ("checkpoint_source_run_id", "unrelated"),
                      "charged": ("charged_seconds", 1000.), "remaining": ("remaining_seconds", 0.),
                      "epochs": ("reserved_epochs", 1000)}[fault]
        prior[key] = value

    def proof(*args, **kwargs):
        if fault == "race":
            repo.upsert_run({**repo.get_run("run"), "changed_during_proof": True})
        return copy.deepcopy(prior)

    monkeypatch.setattr("dsnnml.service.tpe_supervision.inspect_stopped_tpe_retry", proof)
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        supervision.inspect_closed_retry_preparation_source(repo, root, root.name, "simulated")
    assert repo.get_run(root.name) == before and _files(root) == files
