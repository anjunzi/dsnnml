"""Vector unused-attempt closure; fixtures do not approve numerical recovery."""

import pytest

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_delivery_preparation_supervision import (
    MultiTPEDeliveryPreparationStopRecorder,
)
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_preparation_supervision import MultiTPERetryVerificationStopRecorder
from dsnnml.service.tpe_supervision import MultiTPERegisteredRootStopRecorder
from dsnnml.service.tpe_unstarted import (
    _inspect,
    close_unstarted_multi_tpe_run,
    close_unstarted_tpe_run,
)
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def unused(tmp_path, kind):
    if kind == "root":
        repo, root = setup(tmp_path)
    else:
        repo, root, source = _source(tmp_path)
        if kind == "recovery":
            source = _status(repo, root, {**source["run"], "tpe_export_settlement": {
                "charged_seconds": 20., "remaining_seconds": 100., "reserved_epochs": 2,
                "settlement_performed": True}}, "failed")
        proposal = child(source, kind)
        repo.reserve_retry(source=source, initial_run=proposal)
        root = tmp_path / proposal["job_id"]
        _status(repo, root, proposal, "running")
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_multi_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    cls = {"root": MultiTPERegisteredRootStopRecorder, "training": MultiTPERetryVerificationStopRecorder,
           "recovery": MultiTPEDeliveryPreparationStopRecorder}[kind]
    owner = cls(repo, request, order, **({"stage": "verification"} if kind == "recovery" else {}))
    return repo, root, owner


@pytest.mark.parametrize("kind", ["root", "training", "recovery"])
@pytest.mark.parametrize("canceled", [False, True])
def test_unused_vector_close_preserves_ancestry_and_blocks_late_owner(tmp_path, kind, canceled):
    repo, root, owner = unused(tmp_path, kind)
    source = repo.get_run_with_order("run") if kind != "root" else None
    source_files = _files(tmp_path / "run") if source else None
    reader = ReadOnlyRunRepository(repo.db_path)
    outcome = "canceled" if canceled else "failed"
    proof = _inspect(reader, tmp_path, root.name, outcome=outcome, _multi=True)
    assert not proof["execution_started"] and not proof["cumulative_budget_verified"]
    assert proof["attempt_charged_seconds"] == 0. and not proof["recovery_authorized"]
    with pytest.raises(ValueError):
        close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="wrong contract")
    final, reused = close_unstarted_multi_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="unused")
    assert not reused and final["status"] == outcome
    files = _files(root)
    with pytest.raises(ValueError):
        owner.arm()
    assert not owner.armed and _files(root) == files
    assert close_unstarted_multi_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="unused") == (final, True)
    closed = _inspect(reader, tmp_path, root.name, outcome=outcome, closed=True, _multi=True)
    assert not closed["cumulative_budget_verified"] and not closed["recovery_authorized"]
    assert _files(root) == files
    if source:
        assert repo.get_run_with_order("run") == source and _files(tmp_path / "run") == source_files


@pytest.mark.parametrize("kind", ["root", "training", "recovery"])
@pytest.mark.parametrize("fault", ["armed", "late_intent", "status", "publication"])
def test_unused_vector_close_rejects_worker_intent_or_changed_replica(tmp_path, monkeypatch, kind, fault):
    repo, root, owner = unused(tmp_path, kind)
    if fault == "armed":
        owner.arm()
    elif fault == "late_intent":
        original = repo._assert_authority

        def race(connection, records):
            original(connection, records)
            (root / "tpe-owner-intent.json").write_text("{}")

        monkeypatch.setattr(repo, "_assert_authority", race)
    else:
        (root / ("status.json" if fault == "status" else "card.json")).write_text("{}")
    before = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        close_unstarted_multi_tpe_run(repo, tmp_path, root.name, canceled=True, reason="must preserve ownership")
    assert repo.get_run_with_order(root.name) == before


@pytest.mark.parametrize("canceled", [None, 0, 1, "false"])
def test_unused_vector_close_requires_explicit_boolean(canceled):
    with pytest.raises(ValueError):
        close_unstarted_multi_tpe_run(None, None, None, canceled=canceled, reason="invalid")
