"""Original CNN temporal inference description via real production HTTP."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- qualified native initialization order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.fixture(scope="module")
def original_cnn(trained_source, tmp_path_factory):
    from dsnnml.service.cnn_temporal_source_validation import _validate

    request = body(tmp_path_factory.mktemp("cnn-original-description"))
    checked = _validate({"parent": str(trained_source), "body": request})
    assert checked["valid"], checked
    graph = recipe(trained_source.name, checked["report"]["source"]["source_identity"], request["parameters"])
    graph["nodes"][1]["parameters"] = dict(OPTIONS, epochs=1)
    request_body = dict(name="Original CNN description", initialization_policy="fresh", recipe_snapshot=graph,
                        data_bindings={"cnn.training_data": request["artifact"]}, device="cpu",
                        requested_delivery_format="onnx",
                        delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
    with TestClient(create_app(jobs_dir=trained_source.parent)) as api:
        response = api.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        run = response.json()["job_id"]
        state = _wait(api, run)
        assert state["status"] == "succeeded", state
        order = api.get(f"/production-orders/{state['order_id']}").json()["order"]
    return trained_source.parent / run, order, trained_source


def test_original_builtin_cnn_description_binds_actual_export_and_frozen_source(original_cnn):
    root, order, parent = original_cnn
    # VAR-02 generates v2 facts; this still does not grant v4 output permission.
    source_order = json.loads((parent / "order.json").read_bytes())
    if "component_definition" in source_order["recipe_snapshot"]["nodes"][0]["parameters"]:
        assert json.loads((root / "inference_metadata.json").read_bytes())["schema_version"] == "cnn-temporal-inference-metadata-v2"
        return
    raw = (root / "inference_metadata.json").read_bytes()
    value = json.loads(raw)
    assert value["schema_version"] == "cnn-temporal-inference-metadata-v1"
    assert value["execution_shape"] == "cnn_temporal_v1" and "component" not in value
    assert value["source_run_id"] == root.name and value["order_id"] == order["order_id"]
    assert value["cnn_source"]["source_job_id"] == parent.name
    assert value["cnn_source"]["source_identity"] == order["recipe_snapshot"]["nodes"][0]["parameters"]["expected_source_identity"]
    assert value["geometry"] == {"kind": "fixed_regular_grid", "spatial_shape": [3, 4],
                                  "physical_coordinates": None, "coordinate_unit": None, "coordinate_system": None}
    assert value["temporal"] == {"sequence_length": 2, "sampling_interval": .5, "time_unit": "s",
                                  "prediction_horizon_steps": 1, "training_window_stride": 1,
                                  "mode": "observed_history_one_step"}
    assert value["inference"]["inputs"] == [{"name": "grid_history", "dtype": "float32", "shape": ["batch", 48]}]
    assert value["inference"]["outputs"] == [{"name": "next_targets", "dtype": "float32", "shape": ["batch", 1]}]
    assert value["inference"]["state"] == "none" and value["inference"]["flatten_order"] == "time_then_NCHW_C_order"
    stage = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "lstm")
    assert stage["outputs"]["inference_metadata"] == dict(path="inference_metadata.json",
        size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    assert b"file://" not in raw and str(root).encode() not in raw
    metadata_schema().validate(value)


def metadata_schema():
    import jsonschema

    path = Path(__file__).resolve().parents[2] / "contracts/cnn-temporal-inference-metadata-v1.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_cnn_metadata_schema_is_strict_and_does_not_grant_execution():
    schema = metadata_schema().schema
    assert schema["additionalProperties"] is False
    assert schema["properties"]["execution_shape"] == {"const": "cnn_temporal_v1"}
    assert schema["properties"]["inference"]["properties"]["training_resume_supported"] == {"const": False}


builtin = pytest.mark.parametrize("trained_source", [False], indirect=True, ids=["builtin"])


def reader_args(original_cnn):
    root, order, _ = original_cnn
    stage = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "lstm")
    return dict(root=root, model_path=stage["artifacts"]["model"], order=order, source_run_id=root.name,
                receipt=stage["outputs"]["inference_metadata"])


@builtin
def test_cnn_metadata_reader_needs_neither_original_cnn_nor_input_and_never_writes(original_cnn):
    from dsnnml.service.cnn_temporal_inference_metadata import validate_cnn_temporal_metadata

    root, order, parent = original_cnn
    args = reader_args(original_cnn)
    data = ArtifactRef.from_value(order["data_bindings"]["cnn.training_data"]).local_path(verify_checksum=False)
    assert data is not None
    before, source_before = files(root), files(parent)
    held_data, held_parent = data.with_suffix(".unavailable"), parent.with_name(parent.name + "-held")
    data.rename(held_data)
    try:
        parent.rename(held_parent)
        try:
            value = validate_cnn_temporal_metadata(**args)
            assert value == json.loads((root / "inference_metadata.json").read_bytes())
            assert not data.exists() and not parent.exists() and files(root) == before
        finally:
            held_parent.rename(parent)
    finally:
        held_data.rename(data)
    assert files(parent) == source_before


@builtin
def test_original_cnn_metadata_writer_never_overwrites_or_backfills_runtime_policy(original_cnn):
    from types import SimpleNamespace

    from dsnnml.service.cnn_temporal_inference_metadata import write_cnn_temporal_metadata
    from dsnnml.service.node_runner import NodeRuntimeResources

    root, order, _ = original_cnn
    before = files(root)
    runtime = NodeRuntimeResources.from_local_workspace(root.name, root, device="cpu", metadata={"production_order": order})
    with pytest.raises(FileExistsError):
        write_cnn_temporal_metadata(SimpleNamespace(runtime=runtime), model_path=root / "onnx/blackbox_step.onnx")
    legacy = dict(order, initialization_policy="runtime_policy")
    runtime = NodeRuntimeResources.from_local_workspace(root.name, root, device="cpu", metadata={"production_order": legacy})
    assert write_cnn_temporal_metadata(SimpleNamespace(runtime=runtime), model_path=root / "onnx/blackbox_step.onnx") is None
    assert files(root) == before


@builtin
@pytest.mark.parametrize("fault", ["period", "layout", "target", "source", "source_digest", "model_identity",
                                  "coordinates", "model_digest", "order", "run", "normalization", "extra"])
def test_rehashed_cnn_metadata_cannot_change_original_semantics(original_cnn, fault):
    from dsnnml.service.cnn_temporal_inference_metadata import validate_cnn_temporal_metadata

    args = reader_args(original_cnn)
    path = args["root"] / "inference_metadata.json"
    original = path.read_bytes()
    value = json.loads(original)
    if fault == "period":
        value["temporal"]["sampling_interval"] = 9
    elif fault == "layout":
        value["inference"]["flatten_order"] = "time_then_NHWC_C_order"
    elif fault == "target":
        value["variables"]["targets"] = ["wrong"]
    elif fault == "source":
        value["cnn_source"]["source_job_id"] = "wrong"
    elif fault == "source_digest":
        value["cnn_source"]["source_identity"] = "0" * 64
    elif fault == "model_identity":
        value["model_identity"] = "0" * 64
    elif fault == "coordinates":
        value["geometry"]["physical_coordinates"] = [[0, 0]]
    elif fault == "model_digest":
        value["model"]["checksum"] = "sha256:" + "0" * 64
    elif fault == "order":
        value["order_id"] = "wrong"
    elif fault == "run":
        value["source_run_id"] = "wrong"
    elif fault == "normalization":
        value["inference"]["normalization"] = "external"
    else:
        value["checkpoint"] = "not-a-published-role"
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    try:
        path.write_bytes(raw)
        args["receipt"] = dict(path=path.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
        with pytest.raises(ValueError):
            validate_cnn_temporal_metadata(**args)
        assert path.read_bytes() == raw
    finally:
        path.write_bytes(original)


@builtin
def test_cnn_annotated_onnx_matches_native_for_batch1_2_4(original_cnn):
    import onnxruntime as ort
    import torch

    from dsnnml.models.cnn_temporal import FrozenCNNLSTM
    from dsnnml.service.cnn_temporal_source import load_cnn_temporal_source
    from dsnnml.service.parent_snapshot import decode_snapshot_bytes

    root, order, parent = original_cnn
    snapshot = decode_snapshot_bytes((root / "cnn_temporal/model.pt").read_bytes())
    parameters = order["recipe_snapshot"]["metadata"]["cnn_temporal_data"]
    binding = order["data_bindings"]["cnn.training_data"]
    encoder, _ = load_cnn_temporal_source(parent, parameters, binding["checksum"][7:],
        expected_source_identity=order["recipe_snapshot"]["nodes"][0]["parameters"]["expected_source_identity"])
    model = FrozenCNNLSTM(encoder, parameters["sequence_length"],
        torch.tensor(snapshot["source"]["target_mean"]), torch.tensor(snapshot["source"]["target_scale"]),
        hidden_dims=[4, 3], dropout=.2).eval()
    model.load_state_dict(snapshot["state_dict"], strict=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession((root / "onnx/blackbox_step.onnx").read_bytes(),
                                    sess_options=options, providers=["CPUExecutionProvider"])
    for batch in (1, 2, 4):
        x = np.linspace(-.2, 1.3, batch * 48, dtype=np.float32).reshape(batch, 48)
        actual = session.run(None, {"grid_history": x})[0]
        with torch.no_grad():
            expected = model(torch.from_numpy(x)).numpy()
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        individually = np.concatenate([session.run(None, {"grid_history": row[None]})[0] for row in x])
        np.testing.assert_allclose(actual, individually, rtol=1e-4, atol=1e-5)


@builtin
@pytest.mark.parametrize("fault", ["missing_receipt", "receipt_digest", "wrong_order", "wrong_run", "missing_file"])
def test_cnn_metadata_requires_original_owner_identity_and_bytes(original_cnn, fault):
    import copy

    from dsnnml.service.cnn_temporal_inference_metadata import validate_cnn_temporal_metadata

    args = copy.deepcopy(reader_args(original_cnn))
    path = args["root"] / "inference_metadata.json"
    original = path.read_bytes()
    if fault == "missing_receipt":
        args["receipt"] = None
    elif fault == "receipt_digest":
        args["receipt"]["checksum"] = "sha256:" + "0" * 64
    elif fault == "wrong_order":
        args["order"]["recipe_snapshot"]["metadata"]["cnn_temporal_data"]["sample_period_seconds"] = .75
    elif fault == "wrong_run":
        args["source_run_id"] = "wrong-run"
    else:
        path.rename(path.with_suffix(".held"))
    try:
        with pytest.raises((ValueError, OSError)):
            validate_cnn_temporal_metadata(**args)
    finally:
        if fault == "missing_file":
            path.with_suffix(".held").rename(path)
    assert path.read_bytes() == original


@builtin
@pytest.mark.parametrize("fault", ["no_facts", "duplicate_facts", "nonfinite_facts", "wrong_width", "static_batch", "external_tensor"])
def test_rehashed_cnn_model_cannot_bypass_original_export_semantics(original_cnn, tmp_path, fault):
    from dsnnml.service.cnn_temporal_inference_metadata import (
        FACTS_KEY,
        validate_cnn_temporal_metadata,
    )

    root, order, _ = original_cnn
    model = onnx.load_model_from_string((root / "onnx/blackbox_step.onnx").read_bytes())
    if fault == "no_facts":
        model.ClearField("metadata_props")
    elif fault == "duplicate_facts":
        item = model.metadata_props.add()
        item.key, item.value = FACTS_KEY, "{}"
    elif fault == "nonfinite_facts":
        item = next(p for p in model.metadata_props if p.key == FACTS_KEY)
        value = json.loads(item.value)
        value["model_identity"] = float("nan")
        item.value = json.dumps(value)
    elif fault == "wrong_width":
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 49
    elif fault == "static_batch":
        model.graph.input[0].type.tensor_type.shape.dim[0].dim_value = 1
    else:
        tensor = model.graph.initializer[0]
        tensor.data_location = onnx.TensorProto.EXTERNAL
        item = tensor.external_data.add()
        item.key, item.value = "location", "never-read-external.bin"
    payload = model.SerializeToString()
    model_path = tmp_path / "model.onnx"
    model_path.write_bytes(payload)
    description = json.loads((root / "inference_metadata.json").read_bytes())
    description["model"] = dict(size_bytes=len(payload), checksum="sha256:" + hashlib.sha256(payload).hexdigest())
    raw = json.dumps(description, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    metadata_path = tmp_path / "inference_metadata.json"
    metadata_path.write_bytes(raw)
    before = files(tmp_path)
    with pytest.raises(ValueError):
        validate_cnn_temporal_metadata(root=tmp_path, model_path=model_path, order=order, source_run_id=root.name,
            receipt=dict(path=metadata_path.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest()))
    assert files(tmp_path) == before
