"""Request/ledger binding only: temporary SQLite, no training or data reads."""

import hashlib
import json
import os
from dataclasses import replace

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.cnn_control_authority import reconstruct_control_request
from dsnnml.service.cnn_control_budget import FIELD
from dsnnml.service.cnn_control_budget_clock import start_control_budget_clock
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_cnn_control_budget import reserve
from tests.service.test_cnn_control_plan import fixture
from tests.service.test_cnn_control_preview import source


def prepared(tmp_path):
    repo = ProductionOrderRepository(tmp_path)
    workspace = tmp_path / "root"
    workspace.mkdir()
    context, _, _ = fixture()
    context.parameters["input_variables"] = ["x"]
    _, plan = source()
    artifact = ArtifactRef("dataset", checksum="sha256:" + "a" * 64, version="1")
    order = {"order_id": "order", "requested_delivery_format": "onnx", "delivery_options": {},
        "recipe_snapshot": {"graph_id": "graph", "name": "CNN", "nodes": [
        {"node_id": "cnn", "component": "CNNFieldEncoder", "parameters": context.parameters,
         "kind": "neural_network", "trainable": True, "input_ports": ["training_data"], "output_ports": ["predictions"]}],
         "edges": [], "output_node": "cnn", "training_mode": "staged"},
        "data_bindings": {"cnn.training_data": artifact.to_dict()}}
    repo.reserve(order=order, job_id="root", request_fingerprint="test", idempotency_key=None)
    run = {"job_id": "root", "root_job_id": "root", "order_id": "order", "attempt": 1,
           "status": "running", "device": "cpu", "delivery_options": {}}
    repo.upsert_run(run)
    (workspace / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (workspace / "status.json").write_text(json.dumps(run), encoding="utf-8")
    request = reconstruct_control_request(repo, tmp_path, "root", plan)["request"]
    return repo, plan, request


def reservation(repo, plan, request):
    return reserve(repo, plan, digest=hashlib.sha256(request.to_json().encode("utf-8")).hexdigest())


def test_bound_request_uses_existing_clock_and_detects_later_mutation(tmp_path):
    repo, plan, request = prepared(tmp_path)
    clock = start_control_budget_clock(repo, reservation(repo, plan, request), request=request, plan=plan)
    assert 0 < clock() <= 10
    request.runtime.metadata["new_field"] = "modified"
    with pytest.raises(ValueError, match="request changed"):
        clock()
    assert repo.get_run("root")[FIELD]["operations"]["op.1"]["state"] == "started"


@pytest.mark.parametrize("fault", ["run", "workspace", "node", "parameters", "data", "gpu", "temporal", "source"])
def test_wrong_request_even_with_its_own_digest_cannot_consume_gate(tmp_path, fault):
    repo, plan, request = prepared(tmp_path)
    if fault == "run":
        request = replace(request, runtime=replace(request.runtime, run_id="other"))
    elif fault == "workspace":
        request = replace(request, runtime=replace(request.runtime, workspace_uri=tmp_path.as_uri()))
    elif fault == "node":
        request = replace(request, envelope=replace(request.envelope, node_id="other"))
    elif fault == "parameters":
        request.envelope.parameters["epochs"] = 4
    elif fault == "data":
        request.envelope.inputs["training_data"] = ArtifactRef("other", checksum="b" * 64)
    elif fault == "gpu":
        request = replace(request, runtime=replace(request.runtime, device="cuda"))
    else:
        request.runtime.metadata.update({"execution_shape": "cnn_temporal_v1"} if fault == "temporal"
                                        else {"resume_source_run_id": "other"})
    reserved = reservation(repo, plan, request)
    before = repo.get_run("root")
    with pytest.raises(ValueError):
        start_control_budget_clock(repo, reserved, request=request, plan=plan)
    assert repo.get_run("root") == before


def test_digest_mismatch_rejected_before_start(tmp_path):
    repo, plan, request = prepared(tmp_path)
    reserved = reservation(repo, plan, request)
    changed = replace(request, request_id="another-request")
    with pytest.raises(ValueError, match="binding differs"):
        start_control_budget_clock(repo, reserved, request=changed, plan=plan)
    assert repo.get_run("root")[FIELD]["operations"]["op.1"]["state"] == "pending"


@pytest.mark.parametrize("missing", ["request", "plan"])
def test_partial_binding_rejected(tmp_path, missing):
    repo, plan, request = prepared(tmp_path)
    reserved = reservation(repo, plan, request)
    args = {"request": request, "plan": plan}
    del args[missing]
    with pytest.raises(ValueError, match="together"):
        start_control_budget_clock(repo, reserved, **args)
    assert repo.get_run("root")[FIELD]["operations"]["op.1"]["state"] == "pending"


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows spawn budget transport")
def test_bound_clock_reaches_actual_child_without_cnn_training(tmp_path):
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
    from dsnnml.service.node_worker import NodeProcessExecutor
    from tests.service.test_node_worker_budget import _child_budget_probe

    repo, plan, request = prepared(tmp_path)
    reserved = reservation(repo, plan, request)
    clocks = []
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _child_budget_probe))
    result = NodeProcessExecutor(timeout_seconds=10).execute(registry, request,
        before_process_start=lambda: clocks.append(start_control_budget_clock(
            repo, reserved, request=request, plan=plan)), remaining_budget=lambda: clocks[0]())
    assert 0 < result.metrics["second"] < result.metrics["first"] < 10
    assert repo.get_run("root")[FIELD]["operations"]["op.1"]["state"] == "started"
