"""Coverage drift guards and shipped request HTTP checks; never dispatch training.

These cross-entrypoint checks complement, not replace, the per-model tests that
compare actual CPU forward/operations with each layer and parameter count.
"""

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.component_registry import component_catalog
from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.service.app import create_app
from scripts.prepare_sample_data import collect

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/api_integration"
SHAPE_FILES = sorted(EXAMPLES.glob("*shape_request.json"))
ORDER_FILES = sorted((ROOT / "sample_data").glob("minimal_*/production_order*.json"))
MODEL_COMPONENTS = {
    "CNNFieldEncoder", "LSTMBlackbox", "TransformerAnomalyDetector", "GNNTopologyModel",
    "SACAgent", "PODReducer", "PODDecoder", "DMDReducer", "RBFLifter", "KrylovReducer",
    "BalancedTruncationReducer", "ModalTruncationCompensator", "PODProjection", "PODIdentification",
    "ResNet18ImageClassifier",
}
GRAPH_ONLY_COMPONENTS = {"FieldSurrogate", "JointTemporalField", "PINNConstraint"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def forbidden(*args, **kwargs):
    pytest.fail("coverage/preflight must never dispatch or train")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # Image preflight requires the default isolated manager. Keep that identity
    # while separately forbidding both submission and numerical execution.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("dsnnml.service.job_manager.JobManager.submit_production_order", forbidden)
        patch.setattr("dsnnml.service.runner.DefaultJobRunner.__call__", forbidden)
        with TestClient(create_app(jobs_dir=tmp_path_factory.mktemp("shape-coverage") / "jobs")) as value:
            yield value


@pytest.fixture(scope="module")
def shipped_orders():
    # Resolves local URIs and verifies original bytes; no generation or training.
    return {entry["path"]: entry for entry in collect() if entry["kind"] == "production_order"}


def test_every_catalog_component_has_an_explicit_shape_layer_and_example():
    catalog = {item.component for item in component_catalog()}
    assert catalog == MODEL_COMPONENTS | GRAPH_ONLY_COMPONENTS
    assert not MODEL_COMPONENTS & GRAPH_ONLY_COMPONENTS
    bodies = [read(path) for path in SHAPE_FILES]
    assert {body["component"] for body in bodies if "component" in body} == MODEL_COMPONENTS
    graph_components = {node["component"] for body in bodies if "graph" in body for node in body["graph"]["nodes"]}
    assert GRAPH_ONLY_COMPONENTS <= graph_components
    for name in GRAPH_ONLY_COMPONENTS:
        report = infer_model_shapes(name, {})
        assert not report["valid"]
        assert report["error_items"][0]["code"] == "SHAPE_COMPONENT_UNSUPPORTED"


def test_current_execution_types_are_covered_by_real_orders_or_explicit_frozen_source(shipped_orders):
    # CNN temporal needs an owned successful source; it is exercised by the
    # actual CPU source HTTP tests, never fabricated by materializing a JSON ID.
    shapes = {entry["execution_shape"] for entry in shipped_orders.values()}
    frozen = read(EXAMPLES / "cnn_temporal_shape_request.json")
    graph = ModelGraph.from_dict(frozen["graph"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    assert profile.shape is ExecutionShape.CNN_TEMPORAL
    # Official CIFAR data is intentionally kept under benchmark, outside synthetic sample_data.
    from scripts.verify_cifar100_production import order_for

    image = ModelGraph.from_dict(order_for(ROOT, "sha256:" + "a" * 64)["recipe_snapshot"])
    image_profile = GraphExecutionProfile.compile(image, ExecutionPlanner.build(image))
    assert image_profile.shape is ExecutionShape.IMAGE_CLASSIFICATION
    assert shapes | {profile.shape.value, image_profile.shape.value} == {item.value for item in ExecutionShape}


def test_all_shipped_designs_run_without_numeric_libraries_or_artifact_access():
    code = '''
import json, sys
class Block:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'numpy', 'torch', 'scipy', 'pandas'}:
            raise ModuleNotFoundError('numeric runtime unavailable', name=fullname.split('.')[0])
sys.meta_path.insert(0, Block())
from dsnnml.domain.model_shapes import infer_model_shapes
from dsnnml.domain.graph_shapes import infer_graph_shapes
from dsnnml.domain.artifacts import ArtifactRef
def forbidden(*args, **kwargs):
    raise AssertionError('design attempted artifact access')
ArtifactRef.local_path = forbidden
for name, body in json.loads(sys.stdin.read()):
    if 'graph' in body:
        result = infer_graph_shapes(body['graph'], body.get('task_dimensions'), body.get('input_shapes'),
            mode=body.get('mode', 'inference'), source_models=body.get('source_models'))
    else:
        result = infer_model_shapes(body['component'], body['parameters'], body.get('task_dimensions'),
            mode=body.get('mode', 'forward'))
    assert result['valid'], (name, result)
assert not {'numpy', 'torch', 'scipy', 'pandas'} & set(sys.modules)
'''
    run = subprocess.run([sys.executable, "-B", "-c", code],
        input=json.dumps([(path.name, read(path)) for path in SHAPE_FILES]),
        text=True, capture_output=True, timeout=30)
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("path", SHAPE_FILES, ids=lambda path: path.stem)
def test_every_shipped_design_request_works_without_runtime_work(client, monkeypatch, path):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    body = read(path)
    original = copy.deepcopy(body)
    monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
    monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
    monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
    monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
    monkeypatch.setattr("dsnnml.service.job_manager.JobManager.submit_production_order", forbidden)
    endpoint = "/model-graphs/infer-shapes" if "graph" in body else "/model-architectures/infer-shapes"
    response = client.post(endpoint, json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["valid"] and result["output_shapes"], result
    assert not result["error_items"]
    assert not result["side_effects"] and not result["dispatch_authorized"]
    assert result["request_sha256"]
    if "source_bindings" in result:
        assert all(not value["weights_verified"] for value in result["source_bindings"].values())
    assert body == original
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("path", ORDER_FILES, ids=lambda path: path.parent.name + "/" + path.name)
def test_shipped_real_data_preflight_has_shape_without_dispatch(client, monkeypatch, shipped_orders, path):
    entry = shipped_orders[path]
    original = copy.deepcopy(entry["body"])
    assets = set(entry["assets"].values())
    before = {asset: hashlib.sha256(asset.read_bytes()).hexdigest() for asset in assets}
    monkeypatch.setattr("dsnnml.service.job_manager.JobManager.submit_production_order", forbidden)
    response = client.post("/production-orders/validate", json=entry["body"])
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["execution_shape"] == entry["execution_shape"]
    shape = result["shape_validation"]
    if sys.platform != "linux" and entry["execution_shape"] == "image_classification_v1":
        # The platform gate runs before data-dependent shape inference.
        assert not result["valid"] and not result["submission_ready"]
        assert [(e["code"], e["message"]) for e in result["error_items"]] == [
            ("PRODUCTION_ORDER_INVALID", "image classification requires Linux and a resolved CPU or CUDA device")
        ]
        assert shape is None
    else:
        assert result["valid"] and result["submission_ready"], result
        assert shape["status"] == "passed", shape
        assert shape["report"]["valid"] and shape["report"]["output_shapes"]
        assert not shape["side_effects"] and not shape["dispatch_authorized"]
    assert entry["body"] == original
    assert before == {asset: hashlib.sha256(asset.read_bytes()).hexdigest() for asset in assets}
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
