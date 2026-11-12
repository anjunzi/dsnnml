"""Declared identities do not attest physical samples or historical parent data."""

import copy

import pytest

from dsnnml.domain.cnn_sample_provenance import check_candidate_samples, sample_manifest
from tests.service.test_candidate_assessment import artifact, comparison  # noqa: F401


def manifest(prefix, sizes=(2, 2, 2)):
    return {"contract_id": "cnn-sample-provenance-v1", "namespace": "synthetic-fixture",
        "splits": {split: {"sample_ids": [prefix + split + str(i) for i in range(size)],
                           "group_ids": [prefix + split] * size}
                   for split, size in zip(("train", "validation", "test"), sizes)}}


def refs():
    return {role: {"metadata": {"sample_provenance": manifest(role)}}
            for role in ("retention_data", "adaptation_data", "candidate_data")}


def test_declared_separation_is_not_source_or_parent_training_proof():
    values = refs()
    training = values.pop("candidate_data")
    before = copy.deepcopy(values)
    report = check_candidate_samples(values, training)
    assert report["status"] == "declared_ids_disjoint"
    assert report["candidate_training_overlap_checked"]
    assert not report["parent_training_overlap_checked"] and not report["source_independence_verified"]
    assert set(report["manifest_sha256"]) == {"retention_data", "adaptation_data", "candidate_data"}
    assert values == before
    assert check_candidate_samples({role: {"metadata": {}} for role in values})["status"] == "not_provided"


@pytest.mark.parametrize("fault", ["partial", "namespace", "sample_overlap", "group_overlap", "training_overlap",
                                  "cross_split", "duplicate", "count", "unknown", "null", "budget"])
def test_bad_manifest_or_declared_leak_is_rejected(fault, monkeypatch):
    values = refs()
    target = values["adaptation_data"]["metadata"]["sample_provenance"]
    old = values["retention_data"]["metadata"]["sample_provenance"]
    if fault == "partial":
        values["candidate_data"]["metadata"].clear()
    elif fault == "namespace":
        target["namespace"] = "another namespace"
    elif fault in ("sample_overlap", "group_overlap"):
        key = "sample_ids" if fault == "sample_overlap" else "group_ids"
        target["splits"]["test"][key][0] = old["splits"]["test"][key][0]
    elif fault == "training_overlap":
        values["candidate_data"]["metadata"]["sample_provenance"]["splits"]["train"]["group_ids"][0] = old["splits"]["test"]["group_ids"][0]
    elif fault == "cross_split":
        target["splits"]["validation"]["group_ids"][0] = target["splits"]["train"]["group_ids"][0]
    elif fault == "duplicate":
        target["splits"]["test"]["sample_ids"][1] = target["splits"]["test"]["sample_ids"][0]
    elif fault == "count":
        with pytest.raises(ValueError, match="actual array rows"):
            sample_manifest(values["adaptation_data"], {"train": 3, "validation": 2, "test": 2})
        return
    elif fault == "unknown":
        target["trusted"] = True
    elif fault == "null":
        values["adaptation_data"]["metadata"]["sample_provenance"] = None
    else:
        monkeypatch.setattr("dsnnml.domain.cnn_sample_provenance.MAX_ROWS", 5)
    training = values.pop("candidate_data")
    with pytest.raises(ValueError):
        check_candidate_samples(values, training)


def test_real_paired_cpu_inference_checks_rows_and_preserves_boundary(comparison, tmp_path):  # noqa: F811
    from dsnnml.service.candidate_assessment import compare_models

    parent, child, spec, parameters = comparison
    for role, ref in spec.items():
        ref["metadata"]["sample_provenance"] = manifest(role)
    training = artifact(tmp_path / "training.npz", 2, parameters)
    training["metadata"]["sample_provenance"] = manifest("training")
    report = compare_models(parent, child, spec, parameters, training_artifact=training, workspace=tmp_path)
    assert report["sample_separation"]["status"] == "declared_ids_disjoint"
    assert not report["source_independence_verified"] and not report["production_approved"]
    assert report["datasets"]["retention_data"]["comparison"]["output"]["rmse_increase"] == 1
    training["metadata"]["sample_provenance"] = manifest("training", (3, 2, 2))
    with pytest.raises(ValueError, match="actual array rows"):
        compare_models(parent, child, spec, parameters, training_artifact=training, workspace=tmp_path)


def test_actual_executor_rejects_bad_row_declarations_before_model_creation(tmp_path, monkeypatch):
    from dsnnml.service.cnn_execution import execute_cnn_field
    from tests.service.test_cnn_execution import _context

    context = _context(tmp_path / "run", parameters={"epochs": 1})
    context.inputs["training_data"].metadata["sample_provenance"] = manifest("wrong")
    monkeypatch.setattr("dsnnml.models.cnn_designed.build_cnn_model", lambda *a: pytest.fail("model constructed"))
    with pytest.raises(ValueError, match="actual array rows"):
        execute_cnn_field(context)


def test_search_identity_pins_manifest_and_validator_source(tmp_path):
    from dsnnml.service.cnn_search_resume import search_identity
    from tests.service.test_cnn_execution import _context

    context = _context(tmp_path / "run", parameters={"epochs": 1})
    before = search_identity(context)
    context.inputs["training_data"].metadata["sample_provenance"] = manifest("ids", (12, 6, 6))
    after = search_identity(context)
    assert "cnn_sample_provenance.py" in after["implementation"]
    assert before["input"] != after["input"]


def test_delivered_schema_limits_match_runtime():
    import json
    from pathlib import Path

    from dsnnml.domain.cnn_sample_provenance import MAX_ROWS, SPLITS

    schema = json.loads((Path(__file__).parents[2] / "contracts/cnn-sample-provenance.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["contract_id"]["const"] == manifest("test")["contract_id"]
    assert set(schema["properties"]["splits"]["required"]) == set(SPLITS)
    assert schema["$defs"]["split"]["properties"]["sample_ids"]["maxItems"] == MAX_ROWS
