"""Read-only authority reconstruction, fake repository and tiny JSON snapshots."""

import json
from copy import deepcopy
from dataclasses import replace

import pytest

from dsnnml.service.cnn_control_authority import reconstruct_control_request
from tests.service.test_cnn_control_plan import fixture
from tests.service.test_cnn_control_preview import source


def prepared(tmp_path):
    context, _, _ = fixture()
    _, plan = source()
    parameters = {**context.parameters, "input_variables": ["x"]}
    order = {"order_id": "order", "requested_delivery_format": "onnx", "delivery_options": {},
        "recipe_snapshot": {"graph_id": "cnn", "name": "Controlled CNN", "nodes": [{
            "node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": True,
            "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": parameters}],
            "edges": [], "output_node": "cnn", "training_mode": "staged"},
        "data_bindings": {"cnn.training_data": {"artifact_id": "not-opened", "checksum": "a" * 64}}}
    run = {"job_id": "root", "root_job_id": "root", "attempt": 1, "order_id": "order",
        "device": "cpu", "status": "running", "delivery_options": {}}
    record = {"run": run, "order": order}
    root = tmp_path / "root"
    root.mkdir()

    def save():
        (root / "order.json").write_text(json.dumps(record["order"]), encoding="utf-8")
        (root / "status.json").write_text(json.dumps(record["run"]), encoding="utf-8")

    class Repository:
        def get_run_with_order(self, identifier):
            assert identifier == "root"
            return deepcopy(record)

    save()
    return Repository(), record, plan, save


def test_authority_rebuild_is_read_only_and_rejects_later_change(tmp_path):
    repo, record, plan, save = prepared(tmp_path)
    before = {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}
    authority = reconstruct_control_request(repo, tmp_path, "root", plan)
    request = authority["request"]
    assert request.request_id == "root:stage-1:cnn"
    assert len(request.envelope.execution_fingerprint) == 64
    assert authority["training_ready"] is False
    reconstruct_control_request(repo, tmp_path, "root", plan, active_request=request)
    assert before == {str(p): p.read_bytes() for p in tmp_path.rglob("*.json")}
    record["order"]["name"] = "changed"
    save()
    with pytest.raises(ValueError, match="authority changed"):
        authority["recheck"]()


@pytest.mark.parametrize("field", ["graph", "stage", "fingerprint", "request", "metadata", "workspace"])
def test_client_identity_cannot_replace_authoritative_reconstruction(tmp_path, field):
    repo, _, plan, _ = prepared(tmp_path)
    request = reconstruct_control_request(repo, tmp_path, "root", plan)["request"]
    if field in {"graph", "stage", "fingerprint"}:
        name = {"graph": "graph_id", "stage": "stage_id", "fingerprint": "execution_fingerprint"}[field]
        request = replace(request, envelope=replace(request.envelope, **{name: "other"}))
    elif field == "request":
        request = replace(request, request_id="other")
    elif field == "workspace":
        request = replace(request, runtime=replace(request.runtime, workspace_uri=tmp_path.as_uri()))
    else:
        request.runtime.metadata["qualified"] = True
    with pytest.raises(ValueError, match="differs from service authority"):
        reconstruct_control_request(repo, tmp_path, "root", plan, active_request=request)


@pytest.mark.parametrize("fault", ["disk", "source", "attempt", "status", "device", "format", "checksum", "parameters"])
def test_inconsistent_or_unsupported_authority_rejected(tmp_path, fault):
    repo, record, plan, save = prepared(tmp_path)
    if fault == "disk":
        (tmp_path / "root/status.json").write_text("{}")
    else:
        if fault in {"source", "attempt", "status", "device"}:
            key, value = {"source": ("source_job_id", "parent"), "attempt": ("attempt", 2),
                "status": ("status", "completed"), "device": ("device", "cuda")}[fault]
            record["run"][key] = value
        elif fault == "format":
            record["order"]["requested_delivery_format"] = "bundle"
        elif fault == "checksum":
            del record["order"]["data_bindings"]["cnn.training_data"]["checksum"]
        else:
            record["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 99
        save()
    with pytest.raises(ValueError):
        reconstruct_control_request(repo, tmp_path, "root", plan)


def test_returned_request_mutation_is_detected(tmp_path):
    repo, _, plan, _ = prepared(tmp_path)
    authority = reconstruct_control_request(repo, tmp_path, "root", plan)
    authority["request"].runtime.metadata["qualified"] = True
    with pytest.raises(ValueError, match="request changed"):
        authority["recheck"]()


def test_control_plan_has_separate_stage_identity(tmp_path):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.initialization import execution_config_digest
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.stage_manifest import stage_fingerprint
    from tests.service.test_cnn_control_registry import changed

    repo, record, plan, _ = prepared(tmp_path)
    first = reconstruct_control_request(repo, tmp_path, "root", plan)["request"]
    second = reconstruct_control_request(repo, tmp_path, "root", changed(plan, budget="other"))["request"]
    graph = ModelGraph.from_dict(record["order"]["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    ordinary = stage_fingerprint(profile, "CNNFieldEncoder", node_id="cnn", inputs=first.envelope.inputs,
        execution_parameters={"__cnn_execution_contract__": "3.0"},
        config_digest=execution_config_digest(profile, record["order"]))
    assert len({first.envelope.execution_fingerprint, second.envelope.execution_fingerprint, ordinary}) == 3
