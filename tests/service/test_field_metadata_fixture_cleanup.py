"""Metadata fault fixtures restore independent files despite intermediate errors."""

import json
from pathlib import Path
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import numpy as np
import pytest

from dsnnml.service import field_inference_metadata as fixed_reader
from dsnnml.service import graph_field_inference_metadata as graph_reader
from tests.service import test_field_inference_metadata as fixed
from tests.service import test_graph_field_inference_metadata as graph
from tests.service import test_rbf_artifact_validation as rbf


def deliveries(root):
    data, model, metadata = root / "source.npz", root / "model.onnx", root / "inference_metadata.json"
    data.write_bytes(b"synthetic source")
    tensor = onnx.numpy_helper.from_array(np.ones((1, 1), dtype=np.float32), "weight")
    model.write_bytes(onnx.helper.make_model(onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["x", "weight"], ["y"])], "synthetic",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 1])],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 1])], [tensor])).SerializeToString())
    value = {"geometry": {"coordinates": [[0], [1]]},
             "inference": {"state_batch_axis": 1, "inputs": [{"shape": ["batch", 1]}]}}
    metadata.write_text(json.dumps(value), encoding="utf-8")
    context = SimpleNamespace(runtime=SimpleNamespace(local_workspace=lambda: root,
        metadata={"production_order": {}}, run_id="synthetic"))
    result = SimpleNamespace(artifacts={"inference_metadata": str(metadata), "onnx_step_model": str(model)},
                             outputs={"inference_metadata": {}})
    return (data, context, result), (root, data, {}), {p: p.read_bytes() for p in (data, model, metadata)}


@pytest.mark.parametrize("failure", ["arguments", "metadata_restore"])
def test_fixed_metadata_fixture_returns_moved_data_after_other_failure(tmp_path, monkeypatch, failure):
    delivery, _, before = deliveries(tmp_path)
    data, context, _ = delivery
    path = tmp_path / "inference_metadata.json"
    error = OSError("synthetic " + failure + " failure")
    if failure == "arguments":
        def workspace():
            assert not data.exists() and data.with_suffix(".unavailable").exists()
            raise error
        context.runtime.local_workspace = workspace
    else:
        reads = []

        def validate(**kwargs):
            reads.append(True)
            if len(reads) == 1:
                return json.loads(before[path])
            raise ValueError("metadata synthetic corruption")

        monkeypatch.setattr(fixed_reader, "validate_fixed_metadata", validate)
        original = Path.write_bytes

        def written(target, value):
            if target == path and value == before[path]:
                raise error
            return original(target, value)

        monkeypatch.setattr(Path, "write_bytes", written)
    with pytest.raises(OSError) as caught:
        fixed.test_original_metadata_rechecks_without_training_data_and_refuses_reordered_coordinates(delivery)
    assert caught.value is error
    assert data.is_file() and data.read_bytes() == before[data]
    assert not data.with_suffix(".unavailable").exists()
    if failure == "metadata_restore":
        assert path.read_bytes() != before[path]  # Do not claim the failed metadata restore succeeded.


@pytest.mark.parametrize("kind", ["fixed", "graph"])
def test_metadata_fixture_restores_original_after_partial_fault_write(tmp_path, monkeypatch, kind):
    fixed_delivery, graph_delivery, before = deliveries(tmp_path)
    path = tmp_path / "inference_metadata.json"
    error = OSError("synthetic partial metadata write")
    original, interrupted = Path.write_bytes, []

    def written(target, value):
        if target == path and value != before[path] and not interrupted:
            interrupted.append(True)
            original(target, b"{partial")
            raise error
        return original(target, value)

    monkeypatch.setattr(Path, "write_bytes", written)
    monkeypatch.setattr(graph, "graph_reader_args", lambda source: {})
    with pytest.raises(OSError) as caught:
        if kind == "fixed":
            fixed.test_metadata_content_must_match_original_order_geometry_and_actual_onnx(fixed_delivery, "state_axis")
        else:
            graph.test_repinned_graph_description_cannot_invent_semantics(graph_delivery, "batch")
    assert caught.value is error and interrupted == [True]
    assert path.read_bytes() == before[path]


@pytest.mark.parametrize("kind", ["fixed", "graph"])
def test_metadata_restore_is_attempted_even_when_model_restore_fails(tmp_path, monkeypatch, kind):
    fixed_delivery, graph_delivery, before = deliveries(tmp_path)
    model, metadata = tmp_path / "model.onnx", tmp_path / "inference_metadata.json"
    error = OSError("synthetic model restore failure")
    original, restored = Path.write_bytes, []

    def written(target, value):
        if target == model and value == before[model]:
            raise error
        if target == metadata and value == before[metadata]:
            restored.append(True)
        return original(target, value)

    def reject(**kwargs):
        assert model.read_bytes() != before[model] and metadata.read_bytes() != before[metadata]
        raise ValueError("embed all tensors synthetic refusal")

    monkeypatch.setattr(Path, "write_bytes", written)
    monkeypatch.setattr(fixed_reader, "validate_fixed_metadata", reject)
    monkeypatch.setattr(graph_reader, "validate_graph_metadata", reject)
    monkeypatch.setattr(graph, "graph_reader_args", lambda source: {"root": tmp_path, "model_path": str(model)})
    with pytest.raises(OSError) as caught:
        if kind == "fixed":
            fixed.test_metadata_cannot_authorize_changed_or_external_model(fixed_delivery, "external_tensor")
        else:
            graph.test_graph_reader_checks_actual_export_even_with_repinned_model_identity(graph_delivery, "wrong_shape")
    assert caught.value is error and restored == [True]
    assert metadata.read_bytes() == before[metadata]
    assert model.read_bytes() != before[model]  # A failed model restore remains visible.


def test_rbf_nan_fixture_depends_on_finiteness_not_an_unrelated_shape_error(tmp_path, monkeypatch):
    original, invalid_shapes = np.isfinite, []

    def bypass(array):
        valid = original(array)
        if not valid.all():
            invalid_shapes.append(array.shape)
        return np.ones_like(valid, dtype=bool)

    # Only this local parser sensitivity check bypasses the finite-value gate.
    # With valid dimensions, the original negative test must fail instead of
    # falsely succeeding on an unrelated shape guard. No model is fitted.
    monkeypatch.setattr(np, "isfinite", bypass)
    with pytest.raises(pytest.fail.Exception, match="DID NOT RAISE"):
        rbf.test_npz_reader_refuses_bad_members_before_numeric_use(tmp_path, "nan")
    assert len(invalid_shapes) == 1 and invalid_shapes[0][0] >= 2
