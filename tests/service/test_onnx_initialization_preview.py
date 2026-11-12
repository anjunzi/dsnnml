"""Order-source contract and read-only isolated mapping; no production Runs."""

import copy
import subprocess
from dataclasses import replace

import onnx  # noqa: F401 -- Windows native import order
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import initialization_policies, validate_initialization
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.onnx_initialization import CONTRACT, plan_import_initialization
from dsnnml.service import onnx_initialization_preview
from dsnnml.training.onnx_import import OnnxImportError
from tests.training import test_onnx_initialization as package_tests


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    return package_tests.artifact.__wrapped__(tmp_path_factory)


def setup_order(tmp_path, artifact):
    package, _, parameters = artifact
    path = tmp_path / "initialization.zip"
    path.write_bytes(package)
    graph = ModelGraph.from_dict({"graph_id": "import-test", "name": "Import test", "output_node": "cnn",
        "training_mode": "staged", "nodes": [{
        "node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": True,
        "input_ports": ["training_data"], "output_ports": ["predictions"], "parameters": parameters}],
        "edges": []})
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    ref = ArtifactRef.from_local_file("init-one", path, kind="model_initialization", format="zip",
                                     metadata={"contract_id": CONTRACT})
    order = {"order_id": "import-order", "device": "cpu", "initialization_policy": "import_onnx",
             "initialization_source": {"contract": CONTRACT, "node_id": "cnn",
                "normalization": "identity_preserve_source_semantics", "artifact": ref.to_dict()}}
    return profile, order, path


def test_order_identity_and_production_gate(tmp_path, artifact):
    profile, order, _ = setup_order(tmp_path, artifact)
    before = copy.deepcopy(order)
    plan = plan_import_initialization(profile, order)
    assert order == before and not plan["training_ready"]
    assert plan["target"] == artifact[2]
    assert plan_import_initialization(profile, dict(order, order_id="another"))["initialization_sha256"] != plan["initialization_sha256"]
    assert "import_onnx" in initialization_policies(profile)
    assert validate_initialization(profile, order) == "import_onnx"
    for policy in ("runtime_policy", "fresh"):
        with pytest.raises(ValueError, match="不能忽略来源"):
            validate_initialization(profile, dict(order, initialization_policy=policy))


@pytest.mark.parametrize("fault", ["policy", "node", "normalization", "checksum", "version", "kind", "extra", "device"])
def test_invalid_order_contract(tmp_path, artifact, fault):
    profile, order, _ = setup_order(tmp_path, artifact)
    source = order["initialization_source"]
    if fault == "policy":
        order["initialization_policy"] = "fresh"
    elif fault == "device":
        order["device"] = "cuda"
    elif fault == "node":
        source["node_id"] = "other"
    elif fault == "normalization":
        source["normalization"] = "fit_training_data"
    elif fault == "extra":
        source["resume"] = True
    else:
        source["artifact"][fault] = ""
    with pytest.raises(ValueError):
        plan_import_initialization(profile, order)


def test_actual_isolated_read_only_validation(tmp_path, artifact):
    profile, order, path = setup_order(tmp_path, artifact)
    before = path.read_bytes()
    report = onnx_initialization_preview.inspect_order_initialization(profile, order)
    assert report["artifact_status"] == "verified" and not report["training_ready"]
    assert "trusted_source_binding" in report["pending_checks"]
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("field", ["incremental", "hpo"])
def test_import_rejects_other_initialization_or_search(tmp_path, artifact, field):
    profile, order, _ = setup_order(tmp_path, artifact)
    node = profile.graph.nodes[0]
    node = replace(node, parameters={**node.parameters, field: {}})
    profile = replace(profile, graph=replace(profile.graph, nodes=(node,)))
    with pytest.raises(ValueError, match="不可与"):
        plan_import_initialization(profile, order)


def test_http_rejects_unregistered_import(tmp_path, artifact):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    profile, order, _ = setup_order(tmp_path, artifact)
    body = {**order, "name": "Not yet admitted", "recipe_snapshot": profile.graph.to_dict()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("fault", ["source_changed", "timeout", "corruption", "network"])
def test_failed_preflight_has_no_outputs(tmp_path, artifact, monkeypatch, fault):
    profile, order, path = setup_order(tmp_path, artifact)
    if fault == "corruption":
        path.write_bytes(b"broken")
    elif fault == "network":
        order["initialization_source"]["artifact"]["uri"] = "https://example.invalid/init.zip"
    else:
        original = subprocess.run
        def run(*args, **kwargs):
            if fault == "timeout":
                raise subprocess.TimeoutExpired(args[0], 20)
            result = original(*args, **kwargs)
            path.write_bytes(b"changed")
            return result
        monkeypatch.setattr(onnx_initialization_preview.subprocess, "run", run)
    with pytest.raises(OnnxImportError):
        onnx_initialization_preview.inspect_order_initialization(profile, order)
    assert list(tmp_path.iterdir()) == [path]
