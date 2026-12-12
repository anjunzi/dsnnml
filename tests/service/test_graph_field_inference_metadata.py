"""Original explicit graph descriptions through production HTTP and receipt reader."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- native import ordering
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_production_inputs import terminal

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def original_graph(tmp_path_factory):
    root = tmp_path_factory.mktemp("original-graph-metadata")
    sample = ROOT / "sample_data/minimal_field_chain"
    body = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    body["initialization_policy"] = "fresh"
    body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    data = root / "source.npz"
    data.write_bytes((sample / "field_training_minimal.npz").read_bytes())
    for ref in body["data_bindings"].values():
        ref["uri"] = data.as_uri()
    jobs = root / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = terminal(api, job)
        assert result["status"] == "succeeded", result
        order = api.get(f"/production-orders/{response.json()['order_id']}").json()["order"]
    return jobs / job, data, order


def test_original_explicit_graph_describes_index_topology_not_physical_coordinates(original_graph):
    root, _, order = original_graph
    raw = (root / "inference_metadata.json").read_bytes()
    value = json.loads(raw)
    assert value["schema_version"] == "graph-field-inference-metadata-v1"
    assert value["component"] == "GNNTopologyModel"
    assert value["source_run_id"] == root.name and value["order_id"] == order["order_id"]
    assert value["topology"] == {
        "kind": "annulus_index_grid", "n_rings": 2, "n_sectors": 4, "node_count": 8,
        "node_index": "ring * n_sectors + sector", "layout": "node_major_variable_minor",
        "physical_coordinates": None, "coordinate_unit": None,
        "position_encoding": "embedded_dimensionless_r_norm_sin_theta_cos_theta"}
    assert value["variables"]["inputs"] == ["baffle_position_x", "baffle_opening_theta", "DPCP", "DPTOT"]
    assert value["variables"]["outputs"] == ["distortion_field_reconstructed"]
    assert value["variables"]["input_units"] == [None] * 4
    assert value["variables"]["output_units"] == [None]
    assert value["inference"] == {
        "inputs": [{"name": "cond", "dtype": "float32", "shape": ["batch", 4]}],
        "outputs": [{"name": "field", "dtype": "float32", "shape": ["batch", 8]}],
        "state": "none", "batch_axis": 0, "input_normalization": "none",
        "pod_decode": "embedded", "spatial_lift": "none"}
    assert set(value["source_data"]) == {"pod.snapshots", "network.conditions"}
    for binding, identity in value["source_data"].items():
        assert identity == {k: order["data_bindings"][binding][k] for k in ("artifact_id", "version", "checksum")}
    decoder = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "reconstruct")
    receipt = decoder["outputs"]["inference_metadata"]
    assert receipt == dict(path="inference_metadata.json", size_bytes=len(raw),
                           checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    assert str(root).encode() not in raw and b"file://" not in raw


def graph_reader_args(original_graph):
    root, _, order = original_graph
    stage = next(s for s in StageManifestStore(root / "stages").list() if s["node_id"] == "reconstruct")
    return dict(root=root, model_path=stage["artifacts"]["onnx_step_model"], order=order,
                source_run_id=root.name, receipt=stage["outputs"]["inference_metadata"])


def test_graph_metadata_reader_needs_no_training_data_and_preserves_every_original_file(original_graph):
    from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata

    root, data, _ = original_graph
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    unavailable = data.with_suffix(".unavailable")
    data.rename(unavailable)
    try:
        observed = validate_graph_metadata(**graph_reader_args(original_graph))
        assert observed == json.loads((root / "inference_metadata.json").read_bytes())
        assert not data.exists()
        assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()} == before
    finally:
        unavailable.rename(data)


@pytest.mark.parametrize("damage", ["topology", "physical", "normalization", "source", "batch", "width", "unit", "order", "extra"])
def test_repinned_graph_description_cannot_invent_semantics(original_graph, damage):
    from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata

    root, _, _ = original_graph
    path = root / "inference_metadata.json"
    original = path.read_bytes()
    value = json.loads(original)
    if damage == "topology":
        value["topology"]["n_sectors"] = 5
    elif damage == "physical":
        value["topology"]["coordinate_unit"] = "m"
    elif damage == "normalization":
        value["inference"]["input_normalization"] = "embedded"
    elif damage == "source":
        value["source_data"]["network.conditions"]["version"] = "different"
    elif damage == "batch":
        value["inference"]["inputs"][0]["shape"] = [4, "batch"]
    elif damage == "width":
        value["inference"]["outputs"][0]["shape"] = ["batch", 9]
    elif damage == "unit":
        value["variables"]["input_units"][0] = "m"
    elif damage == "order":
        value["order_id"] = "unrelated"
    else:
        value["new_field"] = "unsupported"
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    args = graph_reader_args(original_graph)
    try:
        path.write_bytes(raw)
        # An independently changed file is rejected even before semantic parsing.
        with pytest.raises(ValueError):
            validate_graph_metadata(**args)
        # A synthetic owner receipt exercises semantic validation separately;
        # HTTP callers cannot replace the authoritative original receipt.
        args["receipt"] = dict(path="inference_metadata.json", size_bytes=len(raw),
                               checksum="sha256:" + hashlib.sha256(raw).hexdigest())
        with pytest.raises(ValueError):
            validate_graph_metadata(**args)
    finally:
        path.write_bytes(original)


def test_graph_export_batches_match_original_pytorch_checkpoint(original_graph):
    import onnxruntime as ort
    import torch

    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.models.reduction import PODReducer, PODReducerConfig

    root, _, _ = original_graph
    checkpoint = torch.load(root / "checkpoints/network-gnn.pt", map_location="cpu", weights_only=True)
    pod = PODReducer(PODReducerConfig(**checkpoint["pod"]["config"]))
    pod.load_state_dict(checkpoint["pod"]["state_dict"])
    model = GNNTopologyModel(GNNTopologyConfig(**checkpoint["config"])).attach_pod(pod).eval()
    model.load_state_dict(checkpoint["state_dict"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(graph_reader_args(original_graph)["model_path"], sess_options=options,
                                   providers=["CPUExecutionProvider"])
    values = np.array([[0.1, 0.2, 0.3, 0.4], [-0.2, 0.1, 0.4, 0.5],
                       [0.6, 0.4, 0.3, 0.2], [0.2, -0.1, 0.1, 0.7]], dtype=np.float32)
    for batch in (1, 2, 4):
        with torch.no_grad():
            expected = model.reconstruct(torch.from_numpy(values[:batch])).numpy()
        actual = session.run(["field"], {"cond": values[:batch]})[0]
        assert actual.shape == (batch, 8)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        singles = np.concatenate([session.run(["field"], {"cond": row[None]})[0] for row in values[:batch]])
        np.testing.assert_allclose(actual, singles, rtol=1e-5, atol=1e-6)


def test_graph_description_matches_independent_versioned_schema(original_graph):
    import jsonschema

    root, _, _ = original_graph
    schema = json.loads((ROOT / "contracts/graph-field-inference-metadata-v1.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    value = json.loads((root / "inference_metadata.json").read_bytes())
    jsonschema.Draft202012Validator(schema).validate(value)
    value["topology"]["coordinate_unit"] = "m"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("damage", ["wrong_shape", "external_tensor"])
def test_graph_reader_checks_actual_export_even_with_repinned_model_identity(original_graph, damage):
    from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata

    args = graph_reader_args(original_graph)
    model_path = Path(args["model_path"])
    path = args["root"] / "inference_metadata.json"
    original_model, original_metadata = model_path.read_bytes(), path.read_bytes()
    model = onnx.load_model_from_string(original_model)
    if damage == "wrong_shape":
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 5
    else:
        tensor = next(t for t in model.graph.initializer if t.HasField("raw_data"))
        onnx.external_data_helper.set_external_data(tensor, location="must-not-read.bin")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.ClearField("raw_data")
    changed_model = model.SerializeToString()
    value = json.loads(original_metadata)
    value["model"] = dict(size_bytes=len(changed_model), checksum="sha256:" + hashlib.sha256(changed_model).hexdigest())
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    args["receipt"] = dict(path="inference_metadata.json", size_bytes=len(raw),
                           checksum="sha256:" + hashlib.sha256(raw).hexdigest())
    try:
        model_path.write_bytes(changed_model)
        path.write_bytes(raw)
        with pytest.raises(ValueError):
            validate_graph_metadata(**args)
        assert not (args["root"] / "must-not-read.bin").exists()
    finally:
        try:
            model_path.write_bytes(original_model)
        finally:
            path.write_bytes(original_metadata)
