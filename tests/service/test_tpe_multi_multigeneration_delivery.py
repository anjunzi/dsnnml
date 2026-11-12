"""Actual three-generation vector delivery; only root candidates may train."""

import copy
import os

import pytest

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service import test_tpe_multi_supervised_training as chain
from tests.service.test_cnn_progress_inspection import _files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
def test_root_and_recovery_export_failures_then_final_delivery(tmp_path, monkeypatch):
    chain.test_actual_vector_candidates_stop_then_readonly_final_verification(
        tmp_path, monkeypatch, False, "export_failure", recovery_fault="failed")
    chain._assert_recovery_fault_observed(tmp_path, "failed", publication=False)
    repository = ProductionOrderRepository(tmp_path)
    source_root = next(tmp_path.glob("retry-*"))
    source = repository.get_run_with_order(source_root.name)
    bill = source["run"]["tpe_recovery_export_settlement"]
    originals = {name: _files(tmp_path / name) for name in ("run", source_root.name)}
    chain._inspect_delivery_retry(repository, source_root, bill)
    descendants = [path for path in tmp_path.glob("retry-*") if path != source_root]
    assert len(descendants) == 1
    final = repository.get_run_with_order(descendants[0].name)
    assert final["run"]["status"] == "succeeded"
    assert final["run"]["attempt"] == 3
    assert final["run"]["source_job_id"] == source_root.name
    authorities = capture_delivery_authorities(repository, final, _contract=MULTI_CONTRACT)
    assert [item["run"]["job_id"] for item in authorities] == ["run", source_root.name, descendants[0].name]
    completed = final["run"]["tpe_completion"]["finalization"]
    assert completed == final["run"]["tpe_finalization"]
    assert completed["phase"] == "completed"
    assert completed["reserved_epochs"] == 2
    assert completed["charged_seconds"] >= bill["charged_seconds"]
    assert completed["remaining_seconds"] <= bill["remaining_seconds"]
    assert completed["remaining_seconds"] > 0
    assert completed["charged_seconds"] + completed["remaining_seconds"] == pytest.approx(120.)
    assert {name: _files(tmp_path / name) for name in originals} == originals


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
def test_actual_multigeneration_refuses_distant_tamper_and_exhausted_budget(tmp_path, monkeypatch):
    from dsnnml.service.tpe_delivery_recovery import (
        FIELD,
        inspect_multi_delivery_recovery,
        reserve_multi_delivery_recovery,
    )
    from dsnnml.service.tpe_journal import _bytes
    from tests.service.test_tpe_retry_registration import child

    chain.test_actual_vector_candidates_stop_then_readonly_final_verification(
        tmp_path, monkeypatch, False, "export_failure", recovery_fault="failed")
    chain._assert_recovery_fault_observed(tmp_path, "failed", publication=False)
    repository = ProductionOrderRepository(tmp_path)
    source_root = next(tmp_path.glob("retry-*"))
    source = repository.get_run_with_order(source_root.name)
    proposal = child(source, "negative-third")
    repository.reserve_retry(source=source, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    target.mkdir()
    active = {**proposal, "status": "running"}
    with repository._connect() as connection:
        repository._upsert_run(connection, active)
    (target / "order.json").write_bytes(_bytes(source["order"]))
    (target / "status.json").write_bytes(_bytes(active))
    from tests.service.test_cnn_progress_inspection import _forbid_writes

    _forbid_writes(monkeypatch)
    roots = (tmp_path / "run", source_root, target)
    original_files = tuple(_files(root) for root in roots)
    evidence = inspect_multi_delivery_recovery(repository, tmp_path, source_root.name, target.name)
    assert evidence["search_run_id"] == "run" and evidence["checkpoint_run_id"] == source_root.name
    assert not evidence["training_performed"] and not evidence["recovery_authorized"]
    ancestor = tmp_path / "run" / "order.json"
    original = ancestor.read_bytes()
    try:
        ancestor.write_bytes(b"{}")
        tampered = tuple(_files(root) for root in roots)
        with pytest.raises(ValueError):
            inspect_multi_delivery_recovery(repository, tmp_path, source_root.name, target.name)
        assert tuple(_files(root) for root in roots) == tampered
        assert repository.get_run(target.name) == active
    finally:
        ancestor.write_bytes(original)
    exhausted = copy.deepcopy(source["run"])
    exhausted["tpe_recovery_export_settlement"].update(charged_seconds=120., remaining_seconds=0.)
    with repository._connect() as connection:
        repository._upsert_run(connection, exhausted)
    try:
        with pytest.raises(ValueError, match="source bill with remaining budget"):
            reserve_multi_delivery_recovery(repository, tmp_path, source_root.name, target.name)
        assert repository.get_run(target.name) == active and FIELD not in active
        assert not (target / "tpe-delivery-recovery").exists()
    finally:
        with repository._connect() as connection:
            repository._upsert_run(connection, source["run"])
    assert tuple(_files(root) for root in roots) == original_files
