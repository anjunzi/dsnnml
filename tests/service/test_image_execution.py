import sys
from pathlib import Path

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.image_execution import execute_image_classifier
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources


def context(root: Path, *, device="cpu", policy="fresh", parameters=None, token=None):
    runtime = NodeRuntimeResources.from_local_workspace(
        root.name, root, device=device, metadata={"image_initialization_policy": policy},
    )
    return NodeExecutionContext(
        component="ResNet18ImageClassifier", node_id="image", stage_id="stage-1", runtime=runtime,
        inputs={"training_data": ArtifactRef("unreadable", uri=(root / "missing.npz").as_uri())},
        payload={"parameters": parameters or {}}, cancellation_token=token,
    )


@pytest.mark.parametrize("options,message", [
    ({"device": "cuda:-1"}, "CPU"), ({"policy": "runtime_policy"}, "fresh"),
    ({"parameters": {"epochs": True}}, "epochs"), ({"parameters": {"hpo": {}}}, "parameters"),
])
def test_image_execution_refuses_unsupported_requests_before_reading(tmp_path, options, message):
    with pytest.raises(ValueError, match=message):
        execute_image_classifier(context(tmp_path, **options))
    assert list(tmp_path.iterdir()) == []


def test_canceled_image_execution_does_not_read_input_or_create_delivery(tmp_path):
    token = CancellationToken()
    token.request("test")
    with pytest.raises(CancellationRequested, match="image_start"):
        execute_image_classifier(context(tmp_path, token=token))
    assert list(tmp_path.iterdir()) == []


def test_image_duplicate_delivery_does_not_overwrite_or_resume(tmp_path):
    destination = tmp_path / "image_delivery"
    destination.mkdir()
    old_card = destination / "card.json"
    old_card.write_bytes(b"original")
    with pytest.raises(FileExistsError, match="fresh Run"):
        execute_image_classifier(context(tmp_path))
    assert old_card.read_bytes() == b"original"
    assert list(destination.iterdir()) == [old_card]


@pytest.mark.skipif(sys.platform != "linux", reason="native worker branch qualified on Linux")
def test_image_cancel_at_first_optimizer_step_has_no_delivery(tmp_path):
    import numpy as np

    class StopBeforeUpdate(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            if safe_point == "image_optimizer_step":
                self.request("deterministic test at optimizer boundary")
            super().raise_if_requested(safe_point)

    path = tmp_path / "data.npz"
    np.savez_compressed(path, images=np.zeros((1000, 3, 32, 32), dtype=np.uint8),
                        labels=np.repeat(np.arange(100, dtype=np.int64), 10),
                        source_indices=np.arange(1000, dtype=np.int32),
                        split=np.tile(np.array([0] * 8 + [1, 2], dtype=np.uint8), 100))
    original = path.read_bytes()
    execution = context(tmp_path, token=StopBeforeUpdate(), parameters={"batch_size": 4})
    execution.inputs["training_data"] = ArtifactRef.from_local_file(
        "unit-test", path, kind="dataset", format="npz", metadata={"contract_id": "cifar100-train-subset-v1"},
    )
    with pytest.raises(CancellationRequested, match="image_optimizer_step"):
        execute_image_classifier(execution)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
