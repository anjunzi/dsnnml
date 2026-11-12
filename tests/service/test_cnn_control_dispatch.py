"""Real supervisor/qualification/settlement; final training replaced by a probe."""

import json
import os

import pytest

from dsnnml.service import cnn_control_dispatch as dispatch
from dsnnml.service.cnn_control_budget import FIELD
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_cnn_control_assembly import _assembly_probe, assembly
from tests.service.test_cnn_control_qualification import manifest
from tests.service.test_cnn_control_request_binding import reservation


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned-tree control budget settlement")
def test_actual_internal_dispatch_assembles_and_settles_without_training(tmp_path, monkeypatch):
    context, plan, registry, qualifications, _ = assembly(tmp_path, monkeypatch)
    repo = ProductionOrderRepository(tmp_path)
    request = NodeExecutionRequest(context.request_id, context.envelope, context.runtime)
    reserved = reservation(repo, plan, request)
    monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _assembly_probe)
    result = dispatch.execute_controlled_cnn_request(repo, reserved, request, plan, registry, qualifications)
    assert 0 < result.metrics["remaining"] < 10
    ledger = repo.get_run("root")[FIELD]
    assert ledger["active"] is None
    assert ledger["operations"]["op.1"]["state"] == "settled"
    assert ledger["charged_ms"] > 0
    with pytest.raises(NodeExecutionError, match="already consumed"):
        dispatch.execute_controlled_cnn_request(repo, reserved, request, plan, registry, qualifications)
    assert repo.get_run("root")[FIELD] == ledger


def test_revoked_policy_never_consumes_launch_gate(tmp_path, monkeypatch):
    context, plan, registry, qualifications, path = assembly(tmp_path, monkeypatch)
    repo = ProductionOrderRepository(tmp_path)
    request = NodeExecutionRequest(context.request_id, context.envelope, context.runtime)
    reserved = reservation(repo, plan, request)
    path.write_text(json.dumps(manifest(plan, "revoked")), encoding="utf-8")
    with pytest.raises(ValueError, match="qualification_revoked"):
        dispatch.execute_controlled_cnn_request(repo, reserved, request, plan, registry, qualifications)
    assert repo.get_run("root")[FIELD]["operations"]["op.1"]["state"] == "pending"


def test_precanceled_dispatch_does_not_read_authority():
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    token = CancellationToken()
    token.request("test canceled")
    with pytest.raises(CancellationRequested, match="cnn_control_before_dispatch"):
        dispatch.execute_controlled_cnn_request(None, None, None, None, None, None, cancellation_token=token)
