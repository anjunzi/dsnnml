"""Minimal native CNN import execution, identity normalization and recovery."""

import copy
import json
from pathlib import Path

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.cnn_execution import _parameters, _training_fingerprint, execute_cnn_field
from dsnnml.service.cnn_onnx_initialization import initialize_model
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.training.cnn_data import CnnDataset
from dsnnml.training.onnx_cnn_mapping import mapped_state_digest
from tests.service import test_onnx_initialization_preview as fixtures
from tests.training.test_onnx_training_probe import dataset


@pytest.fixture(scope="module")
def artifact(tmp_path_factory):
    return fixtures.artifact.__wrapped__(tmp_path_factory)


def context_for(tmp_path, artifact):
    profile, order, _ = fixtures.setup_order(tmp_path, artifact)
    parameters = {**artifact[2], "epochs": 2, "batch_size": 2, "lr": .001, "seed": 17}
    order["recipe_snapshot"] = profile.graph.to_dict()
    order["recipe_snapshot"]["nodes"][0]["parameters"] = parameters
    _, request = dataset(tmp_path, parameters)
    workspace = tmp_path / "run"
    workspace.mkdir()
    return NodeExecutionContext(component="CNNFieldEncoder", node_id="cnn", stage_id="train",
        execution_fingerprint="c" * 64, payload={"parameters": parameters},
        inputs={"training_data": ArtifactRef.from_value(request["training_data"])},
        runtime=NodeRuntimeResources.from_local_workspace("run", workspace,
            metadata={"onnx_initialization_order": order}))


def test_initial_weights_normalization_and_order_identity(tmp_path, artifact):
    context = context_for(tmp_path, artifact)
    model = build_cnn_model(context.parameters)
    normalization, identity = initialize_model(context, model)
    assert mapped_state_digest(model.state_dict()) == artifact[1]["initial_state_sha256"]
    assert all(torch.equal(value, torch.zeros_like(value) if i % 2 == 0 else torch.ones_like(value))
               for i, value in enumerate(normalization))
    assert identity["optimizer"] == "new"
    first = _training_fingerprint(context, _parameters(context), "a" * 64)
    context.runtime.metadata["onnx_initialization_order"]["order_id"] = "other"
    assert _training_fingerprint(context, _parameters(context), "a" * 64) != first


@pytest.mark.parametrize("stop_epoch", [1, 2])
def test_train_and_completed_checkpoint_restore_without_refitting(tmp_path, artifact, monkeypatch, stop_epoch):
    context = context_for(tmp_path, artifact)
    def forbidden(*args, **kwargs):
        pytest.fail("import must not fit normalization")
    monkeypatch.setattr(CnnDataset, "training_statistics", forbidden)
    first = execute_cnn_field(context)
    payload = torch.load(first.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    report = json.loads(Path(first.artifacts["report"]).read_text(encoding="utf-8"))
    assert report["training"]["initialization"]["policy"] == "import_onnx"
    assert torch.equal(payload["input_mean"], torch.zeros(2))
    assert torch.equal(payload["output_scale"], torch.ones(2))
    checkpoints = []
    def interrupt():
        checkpoints.append(1)
        if len(checkpoints) == stop_epoch:
            raise RuntimeError("simulated interruption after final epoch checkpoint")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        execute_cnn_field(context, _checkpoint_observer=interrupt)
    steps = []
    original_step = torch.optim.Adam.step
    def step(self, *args, **kwargs):
        steps.append(1)
        return original_step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    second = execute_cnn_field(context)
    restored = torch.load(second.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert mapped_state_digest(payload["state_dict"]) == mapped_state_digest(restored["state_dict"])
    assert len(steps) == 2 - stop_epoch


def test_checkpoint_from_other_initialization_order_is_rejected(tmp_path, artifact, monkeypatch):
    context = context_for(tmp_path, artifact)
    def interrupt():
        raise RuntimeError("stop after checkpoint")
    with pytest.raises(RuntimeError, match="stop after checkpoint"):
        execute_cnn_field(context, _checkpoint_observer=interrupt)
    context.runtime.metadata["onnx_initialization_order"]["order_id"] = "different-order"
    def forbidden(*args, **kwargs):
        pytest.fail("different order must not reuse or silently restart training")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    with pytest.raises(ValueError, match="fingerprint_mismatch"):
        execute_cnn_field(context)


def test_node_parameters_cannot_disagree_with_order(tmp_path, artifact):
    context = context_for(tmp_path, artifact)
    context.payload["parameters"] = copy.deepcopy(context.parameters)
    context.payload["parameters"]["lr"] = .02
    with pytest.raises(ValueError, match="完整节点参数"):
        execute_cnn_field(context)
