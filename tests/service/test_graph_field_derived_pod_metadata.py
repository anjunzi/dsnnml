"""Derived POD provenance through production HTTP and the original receipt reader."""

import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.service.app import create_app
from dsnnml.service.graph_field_inference_metadata import validate_graph_metadata
from tests.domain.test_algorithm_definition import draft
from tests.service.minio_field_publication_acceptance import variant_request
from tests.service.test_graph_field_inference_metadata import graph_reader_args
from tests.service.test_s3_graph_field_output_http import graph_outputs
from tests.service.test_s3_production_inputs import terminal


def derived_request(root, variant="sage-no-pinn", modes=2):
    body, data, _, _ = variant_request(root, variant, saved_gnn=True)
    node = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
    raw = draft("PODReducer")
    raw["configuration"].update(n_modes=modes, energy_threshold=.99)
    node["parameters"] = {"component_definition": validate_algorithm_definition(raw, require_digest=False)}
    return body, data


def test_derived_pod_pair_contract_preflight_is_read_only_and_ready(tmp_path):
    body, _ = derived_request(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        checked = api.post("/production-orders/validate", json=body)
        assert checked.status_code == 200
        assert checked.json()["submission_ready"], checked.json()["error_items"]
        assert not checked.json()["side_effects"]
        assert api.get("/jobs").json()["jobs"] == []


@pytest.fixture(scope="module", params=[("sage-no-pinn", 2), ("gat-no-pinn", 2),
                                      ("gat-fixed-pinn", 2), ("sage-two-vars", 2), ("sage-no-pinn", None)])
def original_derived_graph(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("derived-pod-metadata")
    body, data = derived_request(root, *request.param)
    outputs, sdk = graph_outputs(root)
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


def test_original_derived_pod_description_binds_saved_definition_and_actual_rank(original_derived_graph):
    root, _, order = original_derived_graph
    assert (root / "inference_metadata.json").is_file(), "derived POD requires original inference metadata"
    value = validate_graph_metadata(**graph_reader_args(original_derived_graph))
    definition = next(n["parameters"]["component_definition"] for n in order["recipe_snapshot"]["nodes"]
                      if n["component"] == "PODReducer")
    assert value["schema_version"] == "graph-field-inference-metadata-v3"
    assert value["pod_definition"] == definition
    assert value["pod_configuration"]["field_variables"] == value["variables"]["outputs"]
    assert value["pod_configuration"]["n_modes"] == value["pod"]["n_modes"]
    if definition["configuration"]["n_modes"] is not None:
        assert value["pod"]["n_modes"] == definition["configuration"]["n_modes"]
    assert value == json.loads((root / "inference_metadata.json").read_bytes())


def test_derived_pod_metadata_schema(original_derived_graph):
    from jsonschema import Draft202012Validator

    schema = json.loads((Path(__file__).resolve().parents[2] /
                         "contracts/graph-field-inference-metadata-v3.schema.json").read_text("utf-8"))
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(json.loads((original_derived_graph[0] / "inference_metadata.json").read_bytes()))


def test_derived_pod_batches_match_original_checkpoint(original_derived_graph):
    from tests.service.test_graph_field_saved_gnn_metadata import (
        test_saved_gnn_export_batches_match_original_checkpoint as check,
    )

    check(original_derived_graph)


def test_derived_pod_reader_is_readonly_without_source_data(original_derived_graph):
    from tests.service.test_graph_field_inference_metadata import (
        test_graph_metadata_reader_needs_no_training_data_and_preserves_every_original_file as check,
    )

    check(original_derived_graph)


@pytest.mark.parametrize("damage", ["definition", "configuration", "boolean", "requested-rank", "missing", "duplicate", "downgrade"])
def test_derived_pod_rehashed_false_identity_is_rejected(original_derived_graph, tmp_path, damage):
    import copy

    from dsnnml.service.graph_field_inference_metadata import (
        DERIVED_POD_FACTS_KEY,
        SAVED_GNN_FACTS_KEY,
    )
    from tests.service.test_graph_field_saved_gnn_metadata import _copy, _repin

    args, value, model = _copy(original_derived_graph, tmp_path)
    entry = next(p for p in model.metadata_props if p.key == DERIVED_POD_FACTS_KEY)
    facts = json.loads(entry.value)
    if damage == "missing":
        del model.metadata_props[:]
    elif damage == "duplicate":
        model.metadata_props.add().CopyFrom(entry)
    elif damage == "downgrade":
        entry.key = SAVED_GNN_FACTS_KEY
        value["schema_version"] = "graph-field-inference-metadata-v2"
        value.pop("pod_definition")
        value.pop("pod_configuration")
    else:
        if damage == "definition":
            definition = facts["pod_definition"]
            definition.pop("definition_sha256")
            definition["component_id"] = "custom:other-pod"
            facts["pod_definition"] = validate_algorithm_definition(definition, require_digest=False)
        elif damage == "requested-rank":
            definition = facts["pod_definition"]
            definition.pop("definition_sha256")
            definition["configuration"]["n_modes"] = facts["pod"]["n_modes"] + 1
            facts["pod_definition"] = validate_algorithm_definition(definition, require_digest=False)
        elif damage == "boolean":
            facts["pod_configuration"]["n_modes"] = True
        else:
            facts["pod_configuration"]["field_variables"] = ["not-original"]
        entry.value = json.dumps(facts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        value.update({k: copy.deepcopy(facts[k]) for k in ("pod_definition", "pod_configuration")})
    _repin(args, value, model)
    with pytest.raises(ValueError):
        validate_graph_metadata(**args)


@pytest.mark.parametrize("damage", ["definition", "duplicate", "geometry"])
def test_derived_pod_preflight_still_rejects_invalid_order(tmp_path, damage):
    body, _ = derived_request(tmp_path)
    pod, network = [next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == name)
                    for name in ("PODReducer", "GNNTopologyModel")]
    if damage == "definition":
        pod["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
    elif damage == "duplicate":
        pod["parameters"]["n_modes"] = 2
    else:
        network["parameters"]["n_sectors"] = 5
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        response = api.post("/production-orders/validate", json=body)
        assert response.status_code == 200
        assert not response.json()["submission_ready"] and response.json()["error_items"]
        assert api.get("/jobs").json()["jobs"] == []


def test_independent_dataset_validator_does_not_grant_composed_pod_scope(tmp_path):
    from dsnnml.service.dataset_validation import validate_dataset_artifact

    body, _ = derived_request(tmp_path)
    pod = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
    result = validate_dataset_artifact("annulus-field-pairs-v1", body["data_bindings"]["pod.snapshots"],
                                       pod["parameters"]).to_dict()
    assert any(f["code"] == "DATASET_VALIDATION_PARAMETER_INVALID" for f in result["findings"])
