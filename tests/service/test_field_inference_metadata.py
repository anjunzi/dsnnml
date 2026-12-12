"""Original fixed-field delivery at the existing node execution seam."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- native import ordering
import pytest

from dsnnml.service.field_surrogate_execution import execute_field_surrogate
from tests.service.test_field_surrogate_cancellation import _context, _dataset


def context_with_order(tmp_path):
    data = _dataset(tmp_path / "field-data.npz")
    context = _context(tmp_path / "field-run", data, epochs=1)
    order = dict(order_id="field-order", initialization_policy="fresh", requested_delivery_format="onnx",
                 data_bindings={"surrogate.training_data": context.inputs["training_data"].to_dict()})
    return data, replace(context, runtime=replace(context.runtime, metadata={"production_order": order}))


def test_fixed_field_original_metadata_keeps_exact_grid_order_and_embedded_model_identity(tmp_path):
    data, context = context_with_order(tmp_path)
    result = execute_field_surrogate(context)
    assert "inference_metadata" in result.artifacts
    path = Path(result.artifacts["inference_metadata"])
    raw = path.read_bytes()
    value = json.loads(raw)
    assert value["schema_version"] == "field-inference-metadata-v1"
    assert value["component"] == "FieldSurrogate"
    assert value["source_run_id"] == "field-run" and value["order_id"] == "field-order"
    assert value["geometry"]["layout"] == "point_major_variable_minor"
    with np.load(data, allow_pickle=False) as arrays:
        assert value["geometry"]["coordinates"] == arrays["dense_coords"].tolist()
    assert value["geometry"]["node_count"] == 9 and value["geometry"]["coordinate_dim"] == 2
    assert value["geometry"]["coordinate_system"] is None
    assert value["geometry"]["coordinate_unit"] is None
    assert value["variables"]["inputs"] == ["condition_0", "condition_1"]
    assert value["variables"]["outputs"] == ["field_0"]
    assert value["variables"]["physical_inputs"] is None
    assert value["variables"]["physical_outputs"] is None
    assert value["variables"]["input_units"] == [None, None]
    assert value["variables"]["output_units"] == [None]
    assert value["inference"]["batch_size"] == 1
    assert value["inference"]["inputs"] == [
        dict(name="x_t", dtype="float32", shape=[1, 2]),
        dict(name="h_0", dtype="float32", shape=[1, 1, 4]),
        dict(name="c_0", dtype="float32", shape=[1, 1, 4])]
    assert value["inference"]["outputs"][0] == dict(name="field_t", dtype="float32", shape=[1, 9])
    model = Path(result.artifacts["onnx_step_model"]).read_bytes()
    assert value["model"] == dict(size_bytes=len(model), checksum="sha256:" + hashlib.sha256(model).hexdigest())
    assert value["source_data"]["checksum"] == "sha256:" + hashlib.sha256(data.read_bytes()).hexdigest()
    assert result.outputs["inference_metadata"]["checksum"] == "sha256:" + hashlib.sha256(raw).hexdigest()
    assert result.outputs["inference_metadata"]["size_bytes"] == len(raw)
    assert str(tmp_path).encode() not in raw and b"file://" not in raw


@pytest.fixture(scope="module")
def original_delivery(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixed-field-metadata-original")
    data, context = context_with_order(root)
    result = execute_field_surrogate(context)
    return data, context, result


def test_original_metadata_rechecks_without_training_data_and_refuses_reordered_coordinates(original_delivery):
    from dsnnml.service.field_inference_metadata import validate_fixed_metadata

    data, context, result = original_delivery
    path = Path(result.artifacts["inference_metadata"])
    original = path.read_bytes()
    unavailable = data.with_suffix(".unavailable")
    data.rename(unavailable)
    try:
        args = dict(root=context.runtime.local_workspace(), model_path=Path(result.artifacts["onnx_step_model"]),
                    order=context.runtime.metadata["production_order"], source_run_id=context.runtime.run_id,
                    receipt=result.outputs["inference_metadata"])
        observed = validate_fixed_metadata(**args)
        assert observed == json.loads(original)
        damaged = json.loads(original)
        damaged["geometry"]["coordinates"].reverse()
        path.write_text(json.dumps(damaged), encoding="utf-8")
        with pytest.raises(ValueError, match="metadata"):
            validate_fixed_metadata(**args)
        assert not data.exists()
    finally:
        try:
            path.write_bytes(original)
        finally:
            unavailable.rename(data)


@pytest.mark.parametrize("damage", ["state_axis", "field_width", "coordinate_count", "coordinate_finite",
                                     "physical_names", "source_identity", "extra_field", "wrong_model_shape"])
def test_metadata_content_must_match_original_order_geometry_and_actual_onnx(original_delivery, damage):
    from dsnnml.service.field_inference_metadata import validate_fixed_metadata

    _, context, result = original_delivery
    path = Path(result.artifacts["inference_metadata"])
    original = path.read_bytes()
    value = json.loads(original)
    if damage == "state_axis":
        value["inference"]["state_batch_axis"] = 0
    elif damage == "field_width":
        value["inference"]["outputs"][0]["shape"] = [1, 8]
    elif damage == "coordinate_count":
        value["geometry"]["node_count"] = 8
    elif damage == "coordinate_finite":
        value["geometry"]["coordinates"][0][0] = float("nan")
    elif damage == "physical_names":
        value["variables"]["physical_inputs"] = ["invented_x", "invented_y"]
    elif damage == "source_identity":
        value["source_data"]["version"] = "unrelated-version"
    elif damage == "extra_field":
        value["unexpected"] = "unsupported"
    else:
        # Internally consistent metadata is still wrong for the actual exported model.
        for descriptor in value["inference"]["inputs"][1:] + value["inference"]["outputs"][1:]:
            descriptor["shape"][-1] = 5
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    # Exercise content validation independently of authenticity: the owner receipt
    # is supplied by this synthetic fixture, never accepted from an HTTP request.
    receipt = dict(path="inference_metadata.json", size_bytes=len(raw),
                   checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    try:
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            validate_fixed_metadata(root=context.runtime.local_workspace(),
                                    model_path=Path(result.artifacts["onnx_step_model"]),
                                    order=context.runtime.metadata["production_order"],
                                    source_run_id=context.runtime.run_id, receipt=receipt)
    finally:
        path.write_bytes(original)


def test_original_executor_rejects_physical_labels_not_bound_by_order(tmp_path):
    _, context = context_with_order(tmp_path)
    source = replace(context.inputs["training_data"], metadata={"condition_variables": ["pressure", "temperature"]})
    context = replace(context, inputs={"training_data": source})
    with pytest.raises(ValueError, match="metadata"):
        execute_field_surrogate(context)
    assert not (context.runtime.local_workspace() / "inference_metadata.json").exists()


def test_original_field_delivery_matches_native_snapshot_over_nonzero_state_feedback(original_delivery):
    import onnxruntime as ort
    import torch

    from dsnnml.models.field_surrogate import FieldSurrogateStepWrapper
    from dsnnml.service.field_snapshot import validate_field_snapshot

    _, context, result = original_delivery
    payload = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    model = validate_field_snapshot(payload, node_id=context.node_id,
                                    execution_fingerprint=context.execution_fingerprint)
    wrapper = FieldSurrogateStepWrapper(model).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(result.artifacts["onnx_step_model"], sess_options=options,
                                   providers=["CPUExecutionProvider"])
    metadata = json.loads(Path(result.artifacts["inference_metadata"]).read_bytes())
    states = [np.full((1, 1, 4), 0.25, dtype=np.float32), np.full((1, 1, 4), -0.125, dtype=np.float32)]
    native_states = [torch.from_numpy(v.copy()) for v in states]
    for condition in ([0.2, -0.4], [0.7, 0.3], [-0.1, 0.6]):
        x = np.asarray([condition], dtype=np.float32)
        values = [x] + states
        actual = session.run(None, {entry["name"]: value for entry, value in zip(metadata["inference"]["inputs"], values)})
        with torch.no_grad():
            expected = wrapper(torch.from_numpy(x), *native_states)
        for descriptor, observed, reference in zip(metadata["inference"]["outputs"], actual, expected):
            assert list(observed.shape) == descriptor["shape"]
            assert np.isfinite(observed).all()
            np.testing.assert_allclose(observed, reference.numpy(), rtol=1e-5, atol=1e-6)
        states, native_states = actual[1:], list(expected[1:])


def test_original_metadata_matches_published_content_schema(original_delivery):
    import jsonschema

    _, _, result = original_delivery
    schema = json.loads((Path(__file__).resolve().parents[2] / "contracts/field-inference-metadata-v1.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    value = json.loads(Path(result.artifacts["inference_metadata"]).read_bytes())
    validator.validate(value)
    value["inference"]["state_batch_axis"] = 0
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(value)


@pytest.mark.parametrize("damage", ["model_bytes", "external_tensor"])
def test_metadata_cannot_authorize_changed_or_external_model(original_delivery, damage):
    from dsnnml.service.field_inference_metadata import validate_fixed_metadata

    _, context, result = original_delivery
    model_path = Path(result.artifacts["onnx_step_model"])
    metadata_path = Path(result.artifacts["inference_metadata"])
    original_model, original_metadata = model_path.read_bytes(), metadata_path.read_bytes()
    receipt = result.outputs["inference_metadata"]
    try:
        if damage == "model_bytes":
            model_path.write_bytes(original_model + b"changed")
            message = "model identity"
        else:
            model = onnx.load_model_from_string(original_model)
            tensor = model.graph.initializer[0]
            tensor.data_location = onnx.TensorProto.EXTERNAL
            tensor.external_data.add(key="location", value="must-not-read.bin")
            model_bytes = model.SerializeToString()
            model_path.write_bytes(model_bytes)
            value = json.loads(original_metadata)
            value["model"] = dict(size_bytes=len(model_bytes), checksum="sha256:" + hashlib.sha256(model_bytes).hexdigest())
            raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            metadata_path.write_bytes(raw)
            receipt = dict(path="inference_metadata.json", size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
            message = "embed all tensors"
        with pytest.raises(ValueError, match=message):
            validate_fixed_metadata(root=context.runtime.local_workspace(), model_path=model_path,
                                    order=context.runtime.metadata["production_order"],
                                    source_run_id=context.runtime.run_id, receipt=receipt)
    finally:
        try:
            model_path.write_bytes(original_model)
        finally:
            metadata_path.write_bytes(original_metadata)


def test_original_metadata_cannot_be_recreated_over_existing_file(original_delivery):
    from dsnnml.service.field_inference_metadata import write_fixed_metadata

    data, context, result = original_delivery
    path = Path(result.artifacts["inference_metadata"])
    before = path.read_bytes()
    with np.load(data, allow_pickle=False) as source:
        coordinates = source["dense_coords"].copy()
    with pytest.raises(FileExistsError):
        write_fixed_metadata(context, model_path=Path(result.artifacts["onnx_step_model"]),
                             dense_coords=coordinates, n_inputs=2, n_vars=1, hidden_dims=[4])
    assert path.read_bytes() == before
