"""Original saved GNN identity via the existing fixed-field HTTP interfaces."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, validate_gnn_definition
from tests.domain.test_gnn_architecture import draft
from tests.service.minio_field_publication_acceptance import variant_request
from tests.service.test_graph_field_inference_metadata import graph_reader_args
from tests.service.test_s3_graph_field_output_http import graph_outputs
from tests.service.test_s3_production_inputs import terminal


@pytest.fixture(scope="module", params=["sage-no-pinn", "gat-no-pinn", "gat-fixed-pinn", "sage-two-vars"])
def original_saved_graph(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("saved-gnn-metadata")
    body, data, aggregator, _ = variant_request(root, request.param)
    network = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    parameters = network["parameters"]
    for key in STRUCTURAL_FIELDS:
        parameters.pop(key, None)
    parameters["component_definition"] = validate_gnn_definition(draft(aggregator), require_digest=False)
    outputs, sdk = graph_outputs(root)
    from dsnnml.service.app import create_app

    with outputs.store, TestClient(create_app(jobs_dir=root / "jobs", s3_outputs=outputs)) as api:
        checked = api.post("/production-orders/validate", json=body)
        assert checked.status_code == 200 and checked.json()["submission_ready"], checked.text
        response = api.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        run = response.json()["job_id"]
        done = terminal(api, run)
        assert done["status"] == "succeeded" and done.get("publication") is None, done
        assert not sdk.puts and not sdk.objects
        order = api.get(f"/production-orders/{done['order_id']}").json()["order"]
    return root / "jobs" / run, data, order


def test_original_saved_gnn_has_full_definition_and_actual_pod(original_saved_graph):
    from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata

    root, _, order = original_saved_graph
    assert (root / "inference_metadata.json").is_file(), "saved GNN requires original inference metadata"
    value = validate_graph_metadata(**graph_reader_args(original_saved_graph))
    network = next(n for n in order["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    assert value["schema_version"] == "graph-field-inference-metadata-v2"
    assert value["gnn_definition"] == network["parameters"]["component_definition"]
    assert value["gnn_structure"] == {k: value["gnn_definition"]["architecture"][k] for k in STRUCTURAL_FIELDS}
    assert value["pod"]["field_dim"] == value["inference"]["outputs"][0]["shape"][1]
    assert value["pod"]["basis_transpose"]["shape"] == [value["pod"]["n_modes"], value["pod"]["field_dim"]]
    assert value == json.loads((root / "inference_metadata.json").read_bytes())


def test_saved_gnn_metadata_matches_schema(original_saved_graph):
    from jsonschema import Draft202012Validator

    schema = json.loads((Path(__file__).resolve().parents[2] / "contracts/graph-field-inference-metadata-v2.schema.json").read_text("utf-8"))
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(json.loads((original_saved_graph[0] / "inference_metadata.json").read_bytes()))


def test_saved_gnn_reader_needs_no_data_and_preserves_original_files(original_saved_graph):
    from tests.service.test_graph_field_inference_metadata import (
        test_graph_metadata_reader_needs_no_training_data_and_preserves_every_original_file as check,
    )

    check(original_saved_graph)


def test_saved_gnn_export_batches_match_original_checkpoint(original_saved_graph):
    import onnxruntime as ort
    import torch

    from dsnnml.models.gnn_designed import gnn_config_from_snapshot
    from dsnnml.models.gnn_topology import GNNTopologyModel
    from dsnnml.models.reduction import PODReducer, PODReducerConfig

    root, _, _ = original_saved_graph
    checkpoint = torch.load(root / "checkpoints/network-gnn.pt", map_location="cpu", weights_only=True)
    pod = PODReducer(PODReducerConfig(**checkpoint["pod"]["config"]))
    pod.load_state_dict(checkpoint["pod"]["state_dict"])
    model = GNNTopologyModel(gnn_config_from_snapshot(checkpoint["config"])).attach_pod(pod).eval()
    model.load_state_dict(checkpoint["state_dict"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(graph_reader_args(original_saved_graph)["model_path"], sess_options=options,
                                   providers=["CPUExecutionProvider"])
    values = np.array([[0.1, 0.2, 0.3, 0.4], [-0.2, 0.1, 0.4, 0.5],
                       [0.6, 0.4, 0.3, 0.2], [0.2, -0.1, 0.1, 0.7]], dtype=np.float32)
    for batch in (1, 2, 4):
        with torch.no_grad():
            expected = model.reconstruct(torch.from_numpy(values[:batch])).numpy()
        actual = session.run(["field"], {"cond": values[:batch]})[0]
        assert actual.shape == (batch, model.field_dim)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        singles = np.concatenate([session.run(["field"], {"cond": row[None]})[0] for row in values[:batch]])
        np.testing.assert_allclose(actual, singles, rtol=1e-5, atol=1e-6)


def _copy(original, tmp_path):
    args = graph_reader_args(original)
    root = tmp_path / "copy"
    root.mkdir()
    metadata = original[0] / "inference_metadata.json"
    (root / "inference_metadata.json").write_bytes(metadata.read_bytes())
    model = root / "model.onnx"
    model.write_bytes(Path(args["model_path"]).read_bytes())
    args.update(root=root, model_path=model, order=copy.deepcopy(args["order"]))
    return args, json.loads(metadata.read_bytes()), onnx.load_model_from_string(model.read_bytes())


def _repin(args, value, model):
    raw_model = model.SerializeToString()
    args["model_path"].write_bytes(raw_model)
    value["model"] = dict(size_bytes=len(raw_model), checksum="sha256:" + hashlib.sha256(raw_model).hexdigest())
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    (args["root"] / "inference_metadata.json").write_bytes(raw)
    args["receipt"] = dict(path="inference_metadata.json", size_bytes=len(raw), checksum="sha256:" + hashlib.sha256(raw).hexdigest())


def test_saved_gnn_facts_do_not_accept_boolean_structure(original_saved_graph, tmp_path):
    from dsnnml.service.graph_field_inference_metadata import (
        SAVED_GNN_FACTS_KEY,
        validate_graph_metadata,
    )

    args, value, model = _copy(original_saved_graph, tmp_path)
    entry = next(p for p in model.metadata_props if p.key == SAVED_GNN_FACTS_KEY)
    facts = json.loads(entry.value)
    facts["gnn_structure"]["n_layers"] = True
    value["gnn_structure"]["n_layers"] = True
    entry.value = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    _repin(args, value, model)
    with pytest.raises(ValueError):
        validate_graph_metadata(**args)


def test_saved_gnn_cannot_be_relabelled_as_preset_v1(original_saved_graph, tmp_path):
    from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata

    args, value, model = _copy(original_saved_graph, tmp_path)
    params = next(n["parameters"] for n in args["order"]["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    definition = params.pop("component_definition")
    params.update({k: definition["architecture"][k] for k in STRUCTURAL_FIELDS})
    for key in ("gnn_definition", "gnn_structure", "pod", "graph_checksum"):
        value.pop(key)
    value["schema_version"] = "graph-field-inference-metadata-v1"
    value["order_checksum"] = "sha256:" + hashlib.sha256(json.dumps(
        args["order"], ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    _repin(args, value, model)
    with pytest.raises(ValueError):
        validate_graph_metadata(**args)


@pytest.mark.parametrize("damage", ["missing", "duplicate", "definition", "pod-checksum", "pod-name", "pod-shape", "graph", "nonfinite"])
def test_repinned_saved_gnn_cannot_invent_original_facts(original_saved_graph, tmp_path, damage):
    from dsnnml.service.graph_field_inference_metadata import (
        SAVED_GNN_FACTS_KEY,
        validate_graph_metadata,
    )

    args, value, model = _copy(original_saved_graph, tmp_path)
    entry = next(p for p in model.metadata_props if p.key == SAVED_GNN_FACTS_KEY)
    facts = json.loads(entry.value)
    if damage == "missing":
        del model.metadata_props[:]
    elif damage == "duplicate":
        model.metadata_props.add().CopyFrom(entry)
    else:
        if damage == "definition":
            facts["gnn_definition"]["component_id"] = "custom:unrelated"
        elif damage == "pod-checksum":
            facts["pod"]["basis_transpose"]["checksum"] = "sha256:" + "0" * 64
        elif damage == "pod-name":
            facts["pod"]["basis_transpose"]["initializer"] = "not-original-pod"
        elif damage == "pod-shape":
            facts["pod"]["basis_transpose"]["shape"].reverse()
        elif damage == "graph":
            facts["graph_checksum"] = "sha256:" + "0" * 64
        else:
            mean = next(t for t in model.graph.initializer if t.name == facts["pod"]["field_mean"]["initializer"])
            array = onnx.numpy_helper.to_array(mean).copy()
            array[0] = np.nan
            mean.CopyFrom(onnx.numpy_helper.from_array(array, name=mean.name))
            facts["pod"]["field_mean"]["checksum"] = "sha256:" + hashlib.sha256(array.astype("<f4").tobytes()).hexdigest()
            facts["graph_checksum"] = "sha256:" + hashlib.sha256(model.graph.SerializeToString()).hexdigest()
        entry.value = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        for key in ("gnn_definition", "gnn_structure", "pod", "graph_checksum"):
            value[key] = copy.deepcopy(facts[key])
    _repin(args, value, model)
    with pytest.raises(ValueError):
        validate_graph_metadata(**args)
