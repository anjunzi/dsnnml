"""Original temporal metadata through real preset CPU production and its reader."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- preserve native initialization before torch
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_temporal_field_api import wait

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def original_temporal(tmp_path_factory):
    folder = tmp_path_factory.mktemp("original-temporal-metadata")
    sample = ROOT / "sample_data/minimal_same_grid_temporal"
    body = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    data = folder / "source.npz"
    data.write_bytes((sample / "snapshots_minimal.npz").read_bytes())
    body["data_bindings"]["pod.snapshots"]["uri"] = data.as_uri()
    jobs = folder / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = wait(api, job)
        assert result["status"] == "succeeded", result
        order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
    return jobs / job, data, order


def test_original_temporal_metadata_describes_real_stateless_window(original_temporal):
    root, _, order = original_temporal
    raw = (root / "inference_metadata.json").read_bytes()
    value = json.loads(raw)
    assert value["schema_version"] == "temporal-field-inference-metadata-v1"
    assert value["execution_shape"] == "same_grid_temporal_v1" and "component" not in value
    assert value["source_run_id"] == root.name and value["order_id"] == order["order_id"]
    assert value["geometry"] == {"kind": "fixed_ordered_points", "point_ids": ["a", "b", "c"],
                                "physical_coordinates": None, "coordinate_unit": None, "coordinate_system": None}
    assert value["variables"] == {"names": ["pressure"], "units": ["1"], "names_source": "recipe"}
    assert value["temporal"]["sequence_length"] == 3
    assert value["temporal"]["sampling_interval"] == pytest.approx(.1)
    assert value["temporal"]["time_unit"] is None
    assert value["temporal"]["prediction_horizon_steps"] == 1
    assert value["temporal"]["training_window_stride"] == 1
    assert value["temporal"]["mode"] == "observed_history_one_step"
    assert value["inference"] == {
        "inputs": [{"name": "history", "dtype": "float32", "shape": ["batch", 9]}],
        "outputs": [{"name": "next_field", "dtype": "float32", "shape": ["batch", 3]}],
        "state": "none", "batch_axis": 0, "flatten_order": "time_point_variable_C",
        "output_order": "point_variable_C", "pod_encode_decode": "embedded",
        "coefficient_normalization": "embedded", "spatial_lift": "none"}
    decoder = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "decoder")
    assert decoder["outputs"]["inference_metadata"] == dict(
        path="inference_metadata.json", size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    assert b"file://" not in raw and str(root).encode() not in raw


def reader_args(original_temporal):
    root, _, order = original_temporal
    decoder = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "decoder")
    return dict(root=root, model_path=decoder["artifacts"]["model"], order=order,
                source_run_id=root.name, receipt=decoder["outputs"]["inference_metadata"])


def test_original_reader_works_without_data_and_does_not_change_run(original_temporal):
    from dsnnml.service.temporal_inference_metadata import validate_temporal_metadata

    root, data, _ = original_temporal
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    unavailable = data.with_suffix(".unavailable")
    data.rename(unavailable)
    try:
        observed = validate_temporal_metadata(**reader_args(original_temporal))
        assert observed == json.loads((root / "inference_metadata.json").read_bytes())
        assert not data.exists()
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()} == before
    finally:
        unavailable.rename(data)


@pytest.mark.parametrize("section,key,value", [
    ("temporal", "sampling_interval", .2), ("temporal", "time_unit", "s"),
    ("temporal", "sequence_length", 4), ("temporal", "prediction_horizon_steps", 2),
    ("temporal", "mode", "recursive_forecast"), ("projection", "basis_identity", "f" * 64),
    ("projection", "source_identity", "f" * 64), ("projection", "n_modes", 1),
    ("geometry", "point_ids", ["c", "b", "a"]), ("geometry", "coordinate_unit", "m"),
    ("variables", "units", ["Pa"]), ("inference", "state", "external_h_c"),
    ("inference", "coefficient_normalization", "caller_required"),
    ("inference", "inputs", [{"name": "history", "dtype": "float32", "shape": [9, "batch"]}]),
])
def test_repinned_temporal_description_cannot_invent_semantics(original_temporal, section, key, value):
    from dsnnml.service.temporal_inference_metadata import validate_temporal_metadata

    args = reader_args(original_temporal)
    path = args["root"] / "inference_metadata.json"
    original = path.read_bytes()
    changed = json.loads(original)
    changed[section][key] = value
    raw = json.dumps(changed, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    try:
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            validate_temporal_metadata(**args)
        # Only exercises the semantic layer; API callers cannot repin owner receipts.
        args["receipt"] = dict(path=path.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
        with pytest.raises(ValueError):
            validate_temporal_metadata(**args)
    finally:
        path.write_bytes(original)


def test_temporal_export_batches_match_original_pytorch_checkpoint(original_temporal):
    import onnxruntime as ort
    import torch

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.training.temporal_field_artifact import load_temporal_field_model

    root, data, _ = original_temporal
    network = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "network")
    ref = ArtifactRef.from_value(network["output_artifacts"]["predicted_coefficients"])
    fit = load_temporal_field_model(ref.local_path(), sha256=ref.checksum.split(":")[-1],
                                   node_id=ref.metadata["node_id"],
                                   execution_fingerprint=ref.metadata["execution_fingerprint"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(reader_args(original_temporal)["model_path"], sess_options=options,
                                   providers=["CPUExecutionProvider"])
    with np.load(data, allow_pickle=False) as dataset:
        fields = dataset["snapshots"].astype(np.float32)
    histories = np.stack([fields[i:i + 3].reshape(-1) for i in range(4)])
    for batch in (1, 2, 4):
        with torch.no_grad():
            expected = fit.model(torch.from_numpy(histories[:batch])).numpy()
        actual = session.run(["next_field"], {"history": histories[:batch]})[0]
        assert actual.shape == (batch, 3)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        singles = np.concatenate([session.run(["next_field"], {"history": row[None]})[0]
                                  for row in histories[:batch]])
        np.testing.assert_allclose(actual, singles, rtol=1e-4, atol=1e-5)


def test_temporal_description_matches_independent_schema(original_temporal):
    import jsonschema

    schema = json.loads((ROOT / "contracts/temporal-field-inference-metadata-v1.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    value = json.loads((original_temporal[0] / "inference_metadata.json").read_bytes())
    jsonschema.Draft202012Validator(schema).validate(value)
    value["geometry"]["physical_coordinates"] = [[0, 0, 0]]
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("damage", ["shape", "external", "missing_facts", "duplicate_facts", "order_facts", "nonfinite_interval"])
def test_reader_rejects_invalid_actual_export_with_repinned_metadata(original_temporal, damage):
    from dsnnml.service.temporal_inference_metadata import FACTS_KEY, validate_temporal_metadata

    args = reader_args(original_temporal)
    model_path, path = Path(args["model_path"]), args["root"] / "inference_metadata.json"
    original_model, original_metadata = model_path.read_bytes(), path.read_bytes()
    model = onnx.load_model_from_string(original_model)
    if damage == "shape":
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 8
    elif damage == "external":
        tensor = next(t for t in model.graph.initializer if t.HasField("raw_data"))
        onnx.external_data_helper.set_external_data(tensor, location="must-not-read.bin")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.ClearField("raw_data")
    elif damage == "missing_facts":
        model.ClearField("metadata_props")
    elif damage == "duplicate_facts":
        model.metadata_props.add().CopyFrom(next(p for p in model.metadata_props if p.key == FACTS_KEY))
    else:
        entry = next(p for p in model.metadata_props if p.key == FACTS_KEY)
        facts = json.loads(entry.value)
        facts["order_checksum" if damage == "order_facts" else "sampling_interval"] = (
            "sha256:" + "f" * 64 if damage == "order_facts" else float("nan"))
        entry.value = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    changed_model = model.SerializeToString()
    changed = json.loads(original_metadata)
    changed["model"] = dict(size_bytes=len(changed_model), checksum="sha256:" + hashlib.sha256(changed_model).hexdigest())
    raw = json.dumps(changed, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    args["receipt"] = dict(path=path.name, size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    try:
        model_path.write_bytes(changed_model)
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            validate_temporal_metadata(**args)
        assert not (args["root"] / "must-not-read.bin").exists()
    finally:
        model_path.write_bytes(original_model)
        path.write_bytes(original_metadata)


def test_existing_local_unversioned_fresh_order_keeps_original_training_policy(tmp_path):
    from tests.service.test_temporal_field_api import recipe
    from tests.service.test_temporal_field_execution import source

    data = source(tmp_path)
    body = dict(name="local unversioned compatibility", recipe_snapshot=recipe(),
                data_bindings={"pod.snapshots": data.to_dict()}, device="cpu",
                requested_delivery_format="onnx", initialization_policy="fresh")
    body["data_bindings"]["pod.snapshots"].pop("version", None)
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = wait(api, job)
        assert result["status"] == "succeeded", result.get("error", result)
    assert not (tmp_path / "jobs" / job / "inference_metadata.json").exists()


@pytest.mark.parametrize("fault", ["receipt_missing", "receipt_extra", "wrong_run", "wrong_order", "wrong_source"])
def test_reader_requires_original_owner_and_order(original_temporal, fault):
    from dsnnml.service.temporal_inference_metadata import validate_temporal_metadata

    args = json.loads(json.dumps(reader_args(original_temporal), default=str))
    if fault == "receipt_missing":
        args["receipt"] = None
    elif fault == "receipt_extra":
        args["receipt"]["self_approved"] = True
    elif fault == "wrong_run":
        args["source_run_id"] = "different-run"
    elif fault == "wrong_order":
        args["order"]["order_id"] = "different-order"
    else:
        args["order"]["data_bindings"]["pod.snapshots"]["version"] = "different-version"
    with pytest.raises(ValueError):
        validate_temporal_metadata(**args)


def test_original_metadata_is_never_overwritten(original_temporal):
    from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
    from dsnnml.service.temporal_inference_metadata import write_temporal_metadata

    root, _, order = original_temporal
    runtime = NodeRuntimeResources.from_local_workspace(root.name, root, device="cpu", metadata={"production_order": order})
    context = NodeExecutionContext(component="PODDecoder", node_id="decoder", stage_id="stage-3", runtime=runtime)
    original = (root / "inference_metadata.json").read_bytes()
    with pytest.raises(FileExistsError):
        write_temporal_metadata(context, model_path=reader_args(original_temporal)["model_path"])
    assert (root / "inference_metadata.json").read_bytes() == original


@pytest.mark.parametrize("scope", ["legacy", "cuda", "candidate", "custom", "joint", "unversioned"])
def test_unsupported_metadata_scope_does_not_read_model_or_create_receipt(original_temporal, tmp_path, scope):
    from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
    from dsnnml.service.temporal_inference_metadata import write_temporal_metadata

    order = json.loads(json.dumps(original_temporal[2]))
    if scope == "candidate":
        order["recipe_snapshot"]["nodes"][1]["parameters"]["incremental"] = {}
    elif scope == "custom":
        order["recipe_snapshot"]["nodes"][1]["parameters"]["component_definition"] = {}
    elif scope == "joint":
        order["recipe_snapshot"]["training_mode"] = "joint"
    elif scope == "unversioned":
        order["data_bindings"]["pod.snapshots"].pop("version")
    metadata = {} if scope == "legacy" else {"production_order": order}
    runtime = NodeRuntimeResources.from_local_workspace("not-executed", tmp_path,
        device="cuda" if scope == "cuda" else "cpu", metadata=metadata)
    context = NodeExecutionContext(component="PODDecoder", node_id="decoder", stage_id="stage-3", runtime=runtime)
    assert write_temporal_metadata(context, model_path=tmp_path / "does-not-exist.onnx") is None
    assert list(tmp_path.iterdir()) == []
