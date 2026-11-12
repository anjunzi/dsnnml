"""Actual root completion observation with frozen acceptance and no mutations."""

import copy
import os

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_completion import inspect_seeded_root_completion
from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_supervision import execute_owned_root_export
from dsnnml.service.tpe_seed_root_publication_settlement import ROOT_PUBLICATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_publication_supervision import execute_owned_root_publication
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_order import order_fixture
from tests.service.test_tpe_seed_root_execution import registered_root


def published_root(tmp_path, monkeypatch, *, timeout_seconds=None):
    def criteria(path):
        order = order_fixture(path)
        if timeout_seconds is not None:
            order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = timeout_seconds
        order["data_bindings"]["cnn.training_data"].setdefault("metadata", {})["variable_units"] = {
            "mean_temperature": "K", "mean_pressure": "Pa"}
        order["acceptance_criteria"] = [dict(criterion_id=name, metric="r2", operator="gte", threshold=value,
            scope="end_to_end" if name == "lenient" else "output.mean_temperature", unit="1", required=True)
            for name, value in (("lenient", -100.), ("strict", 1.))]
        return order
    monkeypatch.setattr("tests.service.test_tpe_seed_root_execution.order_fixture", criteria)
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    execute_owned_root_export(repository, tmp_path, "run")
    execute_owned_root_publication(repository, tmp_path, "run")
    return repository


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned root completion")
def test_root_completion_is_readonly_and_not_success(tmp_path, monkeypatch):
    repository = published_root(tmp_path, monkeypatch)
    _forbid_writes(monkeypatch)
    reader = ReadOnlyRunRepository(repository.db_path)
    root = tmp_path / "run"
    before = repository.get_run_with_order("run")
    files, rng = _files(root), torch.get_rng_state().clone()
    evidence = inspect_seeded_root_completion(reader, tmp_path, "run")
    assert evidence["version"] == "seeded-tpe-root-completion-evidence-v1"
    assert evidence["acceptance"]["status"] == "failed"
    assert [item["passed"] for item in evidence["acceptance"]["criteria"]] == [True, False]
    assert evidence["acceptance"]["criteria"][0]["actual"] == evidence["summary"]["r2"]
    assert evidence["acceptance"]["criteria"][1]["actual"] == evidence["final_card"]["evaluation"]["per_variable"]["mean_temperature"]["r2"]
    assert evidence["summary"]["acceptance_status"] == "failed" and not evidence["run_success_authorized"]
    assert evidence["reserved_epochs"] == 8
    assert evidence["charged_seconds"] == before["run"][ROOT_PUBLICATION_SETTLEMENT_FIELD]["charged_seconds"]
    assert _files(root) == files and torch.equal(rng, torch.get_rng_state())
    assert repository.get_run_with_order("run") == before and before["run"]["status"] == "running"
    evidence["final_card"]["acceptance"]["status"] = "forged"
    assert evidence["acceptance"]["status"] == "failed"
    token = CancellationToken()
    token.request("stop root completion observation")
    with pytest.raises(CancellationRequested):
        inspect_seeded_root_completion(reader, tmp_path, "run", cancellation_token=token)
    for fault in ("missing", "budget", "uncertain", "succeeded"):
        run = copy.deepcopy(before["run"])
        if fault == "missing":
            run.pop(ROOT_PUBLICATION_SETTLEMENT_FIELD)
        elif fault == "budget":
            run[ROOT_PUBLICATION_SETTLEMENT_FIELD]["remaining_seconds"] += 1
        elif fault == "uncertain":
            run[ROOT_PUBLICATION_SETTLEMENT_FIELD]["phase"] = "commit_uncertain"
        else:
            run["status"] = "succeeded"
        with repository._connect() as connection:
            repository._upsert_run(connection, run)
        with pytest.raises(ValueError):
            inspect_seeded_root_completion(reader, tmp_path, "run")
        assert repository.get_run("run") == run and _files(root) == files
        with repository._connect() as connection:
            repository._upsert_run(connection, before["run"])
    model = root / "onnx/blackbox_step.onnx"
    model.write_bytes(model.read_bytes() + b"changed")
    changed = _files(root)
    with pytest.raises(ValueError):
        inspect_seeded_root_completion(reader, tmp_path, "run")
    assert _files(root) == changed and repository.get_run_with_order("run") == before
