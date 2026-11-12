"""Submission prerequisites are not execution success or reusable permission."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.app import create_app
from dsnnml.service.production_pod_qualification import production_pod_qualification
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order
from tests.service.test_production_pod_observations import forbid_numeric


def reports(body):
    node = body["recipe_snapshot"]["nodes"][0]
    observation = dict(node_id=node["node_id"], component=node["component"], status="passed",
                       cross_file_consistency_verified=True)
    numerical = dict(node_id=node["node_id"], component=node["component"], status="passed",
        numerical_prerequisites_verified=True, projection_artifact_identity_verified=True,
        full_execution_verified=False, report={})
    datasets = [dict(binding_name=name, artifact_id=ref["artifact_id"], artifact_checksum=ref["checksum"],
        contract_id=ref["metadata"]["contract_id"], valid=True, findings=[],
        observed=dict(validation_scope="single_file_only")) for name, ref in body["data_bindings"].items()]
    return datasets, observation, numerical


@pytest.mark.parametrize("fault", ["none", "invalid", "missing_file", "duplicate_file", "checksum",
    "artifact_id", "contract", "single_file_scope", "file_failed", "file_issue", "missing_observation",
    "observation_busy", "cross_file", "node", "component", "missing_numerical", "numerical_busy",
    "numerical_failed", "numerical_flag", "missing_report", "pretend_execution", "projection_identity",
    "extra_binding"])
def test_qualification_is_exact_all_or_nothing_and_pure(tmp_path, fault):
    body = projection_order(tmp_path)
    datasets, observation, numerical = reports(body)
    if fault == "missing_file":
        datasets.pop()
    elif fault == "duplicate_file":
        datasets[-1] = copy.deepcopy(datasets[0])
    elif fault in {"checksum", "artifact_id", "contract"}:
        key = {"checksum": "artifact_checksum", "contract": "contract_id"}.get(fault, fault)
        datasets[0][key] = "wrong"
    elif fault == "single_file_scope":
        datasets[0]["observed"] = {}
    elif fault == "file_failed":
        datasets[0]["valid"] = False
    elif fault == "file_issue":
        datasets[0]["findings"] = [dict(severity="issue")]
    elif fault == "missing_observation":
        observation = None
    elif fault == "observation_busy":
        observation["status"] = "warning"
    elif fault == "cross_file":
        observation["cross_file_consistency_verified"] = False
    elif fault == "node":
        numerical["node_id"] = "other"
    elif fault == "component":
        observation["component"] = "other"
    elif fault == "missing_numerical":
        numerical = None
    elif fault in {"numerical_busy", "numerical_failed"}:
        numerical["status"] = "warning" if fault == "numerical_busy" else "failed"
    elif fault == "numerical_flag":
        numerical["numerical_prerequisites_verified"] = 1
    elif fault == "missing_report":
        numerical["report"] = None
    elif fault == "pretend_execution":
        numerical["full_execution_verified"] = True
    elif fault == "projection_identity":
        numerical["projection_artifact_identity_verified"] = False
    elif fault == "extra_binding":
        body["data_bindings"]["pod.extra"] = body["data_bindings"]["pod.basis"]
    before = copy.deepcopy((body, datasets, observation, numerical))
    result = production_pod_qualification(ModelGraph.from_dict(body["recipe_snapshot"]), body["data_bindings"],
        datasets, observation, numerical, inputs_valid=fault != "invalid")
    details = result["details"]
    assert details["prerequisites_verified"] is (fault == "none")
    assert result["status"] == ("passed" if fault == "none" else "failed" if fault == "invalid" else "warning")
    assert details["verified_bindings"] == (sorted(body["data_bindings"]) if fault == "none" else [])
    assert details["unresolved_bindings"] == ([] if fault == "none" else sorted(body["data_bindings"]))
    assert not details["full_execution_verified"] and not details["physical_provenance_verified"]
    assert not details["reusable_authorization"]
    assert details["execution_checks_pending"] == ["execution", "trajectory_accuracy", "acceptance", "delivery"]
    assert (body, datasets, observation, numerical) == before


@pytest.mark.parametrize("factory", [projection_order, identification_order])
@pytest.mark.parametrize("tamper", [False, True])
def test_real_preflight_then_submit_revalidates_without_reusing_permission(tmp_path, monkeypatch, factory, tamper):
    body = factory(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        with monkeypatch.context() as patch:
            forbid_numeric(patch)
            response = client.post("/production-orders/validate", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["submission_ready"]
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
        groups = {item["name"]: item for item in report["checks"]}
        qualification = groups["pod_submission"]["details"]
        assert qualification["prerequisites_verified"] and not qualification["full_execution_verified"]
        assert qualification["verified_bindings"] == sorted(body["data_bindings"])
        assert groups["datasets"]["details"]["unverified_count"] == 0
        assert groups["datasets"]["details"]["single_file_unverified_count"] == len(body["data_bindings"])
        assert groups["datasets"]["details"]["specialized_verified_count"] == len(body["data_bindings"])
        assert all(not item["observed"]["whole_order_admission_verified"] for item in report["dataset_validations"])
        assert any(item["code"] == "POD_WHOLE_ORDER_NOT_VERIFIED" for item in report["warning_items"])
        # Even a genuine prior report is not an input accepted by either API.
        injected = {**body, "checks": report["checks"]}
        assert client.post("/production-orders/validate", json=injected).status_code == 422
        assert client.post("/production-orders", json=injected).status_code == 422
        if tamper:
            binding = next(name for name in body["data_bindings"] if name.endswith(".basis"))
            ArtifactRef.from_value(body["data_bindings"][binding]).local_path().write_bytes(b"changed after preview")
            repeated = client.post("/production-orders/validate", json=body).json()
            assert not repeated["valid"] and not repeated["submission_ready"]
        submitted = client.post("/production-orders", json=body)
        assert submitted.status_code == 202, submitted.text
        job = _wait(client, submitted.json()["job_id"])
        assert job["status"] == ("failed" if tamper else "succeeded"), job
        if not tamper:
            assert client.get("/jobs/" + job["job_id"] + "/bundle").status_code == 200


def test_other_components_do_not_get_pod_qualification():
    from types import SimpleNamespace

    graph = SimpleNamespace(nodes=[SimpleNamespace(component="CNNFieldEncoder")])
    assert production_pod_qualification(graph, {}, [], None, None, inputs_valid=True) is None


def test_submission_group_is_accepted_by_public_response_schema():
    from dsnnml.service.schemas import ProductionOrderPreflightCheck

    group = dict(name="pod_submission", status="warning", description_zh="提交前条件未齐", details={})
    assert ProductionOrderPreflightCheck.model_validate(group).model_dump() == group
    names = ProductionOrderPreflightCheck.model_json_schema()["properties"]["name"]["enum"]
    assert "pod_submission" in names
