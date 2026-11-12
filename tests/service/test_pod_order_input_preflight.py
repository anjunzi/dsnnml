"""Whole-order declarations/budgets are distinct from single-file qualification.

Input observation must not project; the independent numerical worker may do so.
Budget failures are injected limits, not capacity/stress acceptance.
"""

import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_production_pod_observations import (
    forbid_numeric,
    identification_order,
    projection_order,
)


def check(client, body, *, ready=False):
    response = client.post("/production-orders/validate", json=body)
    assert response.status_code == 200, response.text
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
    result = response.json()
    assert result["submission_ready"] is ready
    return result, next(item for item in result["checks"] if item["name"] == "pod_inputs")


def replace_arrays(tmp_path, binding, arrays):
    path = tmp_path / "changed.npz"
    np.savez(path, **arrays)
    return ArtifactRef.from_local_file(binding["artifact_id"], path, kind="dataset", format="npz",
        version=binding["version"], metadata=copy.deepcopy(binding["metadata"])).to_dict()


def arrays_of(binding):
    with np.load(ArtifactRef.from_value(binding).local_path(), allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


@pytest.mark.parametrize("factory", [identification_order, projection_order])
def test_valid_whole_inputs_reuse_one_observation_and_do_not_grant_qualification(tmp_path, monkeypatch, factory):
    from dsnnml.service import production_pod_observations as module

    body = factory(tmp_path)
    # A syntactically valid declaration is deliberately NOT the actual bundle hash.
    if factory is projection_order:
        body["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"] = "0" * 64
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    original, calls = module._observe, []

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(module, "_observe", counted)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        report, group = check(client, body, ready=factory is identification_order)
    assert group["status"] == "passed", report
    assert report["valid"] is (factory is identification_order)
    if factory is projection_order:
        assert report["pod_numerical_validation"]["status"] == "failed"
        assert any(item["code"] == "POD_PROJECTION_INSPECTION_INVALID" for item in report["error_items"])
    assert calls == [1]
    observation = report["shape_validation"]["specialized_observation"]
    assert observation["cross_file_consistency_verified"]
    assert group["details"]["checks_completed"] == observation["cross_file_checks"]
    assert group["details"]["budget_evidence"] == observation["budget_evidence"]
    for key in ("numerical_admission_verified", "projection_artifact_identity_verified", "physical_provenance_verified"):
        assert group["details"][key] is False
    budget = observation["budget_evidence"]
    if factory is identification_order:
        assert budget == dict(input_elements=40, input_element_limit=1048576,
                              estimated_work=77, estimated_work_limit=50000000)
    else:
        assert budget == dict(return_elements=15, return_element_limit=1048576,
                              multiply_adds=20, multiply_add_limit=50000000)
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


@pytest.mark.parametrize("fault", ["group_overlap", "basis_from_eval", "same_id", "same_bytes",
    "same_numeric", "control_unit", "control_width", "too_few_transitions", "element_budget", "work_budget"])
def test_individually_valid_files_can_fail_whole_order(tmp_path, monkeypatch, fault):
    body = identification_order(tmp_path)
    bindings = body["data_bindings"]
    training, evaluation = bindings["identify.training_0"], bindings["identify.evaluation_0"]
    if fault == "group_overlap":
        evaluation["metadata"]["group_id"] = training["metadata"]["group_id"]
    elif fault == "basis_from_eval":
        bindings["identify.basis"]["metadata"]["fit_group_ids"] = [evaluation["metadata"]["group_id"]]
    elif fault == "same_id":
        evaluation["artifact_id"] = training["artifact_id"]
    elif fault == "same_bytes":
        evaluation.update(uri=training["uri"], checksum=training["checksum"])
    elif fault == "same_numeric":
        bindings["identify.evaluation_0"] = replace_arrays(tmp_path, evaluation,
            dict(reversed(list(arrays_of(training).items()))))
        assert bindings["identify.evaluation_0"]["checksum"] != training["checksum"]
    elif fault == "control_unit":
        evaluation["metadata"]["controls"][0]["unit"] = "kW"
    elif fault == "control_width":
        arrays = arrays_of(evaluation)
        arrays["controls"] = np.repeat(arrays["controls"], 2, axis=1)
        evaluation["metadata"]["controls"].append(dict(name="second-control", unit="W"))
        bindings["identify.evaluation_0"] = replace_arrays(tmp_path, evaluation, arrays)
    elif fault == "too_few_transitions":
        bindings["identify.training_0"] = replace_arrays(tmp_path, training,
            {name: value[:-1] for name, value in arrays_of(training).items()})
    elif fault == "element_budget":
        monkeypatch.setattr("dsnnml.service.pod_identification_execution.TOTAL_ELEMENT_LIMIT", 39)
    else:
        monkeypatch.setattr("dsnnml.service.pod_identification_execution.TOTAL_ESTIMATED_WORK_LIMIT", 76)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        report, group = check(client, body)
    assert all(item["valid"] for item in report["dataset_validations"]), report
    assert len(report["dataset_validations"]) == 3
    assert not report["valid"] and group["status"] == "failed", report
    assert any(item["code"] == "POD_ORDER_INPUTS_INVALID" for item in report["error_items"])
    observation = report["shape_validation"]["specialized_observation"]
    assert not observation["cross_file_consistency_verified"]
    for key in ("budget_evidence", "cross_file_checks", "input_evidence", "task_dimensions", "array_shapes"):
        assert not observation[key]
    assert str(tmp_path) not in str(group)


@pytest.mark.parametrize("cost", [dict(return_elements=1048577, multiply_adds=20),
                                  dict(return_elements=15, multiply_adds=50000001)])
def test_projection_original_rollout_budget_is_blocking_without_running_rollout(tmp_path, monkeypatch, cost):
    body = projection_order(tmp_path)
    monkeypatch.setattr("dsnnml.domain.fixed_pod_geometry.projection_rollout_cost", lambda *args: cost)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        report, group = check(client, body)
    assert all(item["valid"] for item in report["dataset_validations"])
    assert not report["valid"] and group["status"] == "failed"


def test_busy_whole_inputs_warn_without_read_queue_or_partial_evidence(tmp_path, monkeypatch):
    from dsnnml.service import production_pod_observations as module

    body = identification_order(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        assert module._SLOT.acquire(blocking=False)
        try:
            with monkeypatch.context() as patch:
                patch.setattr(module, "_observe", lambda *args: pytest.fail("busy must not read"))
                report, group = check(client, body)
        finally:
            module._SLOT.release()
        assert report["valid"] and group["status"] == "warning"
        assert all(item["valid"] for item in report["dataset_validations"])
        assert not group["details"]["cross_file_consistency_verified"]
        assert any(item["code"] == "POD_ORDER_INPUTS_UNVERIFIED" and item["retryable"]
                   for item in report["warning_items"])
        assert check(client, body, ready=True)[1]["status"] == "passed"


def test_shared_projection_reader_checks_coordinates_without_projection(tmp_path, monkeypatch):
    from dsnnml.service.pod_projection_build import load_projection_inputs

    body = projection_order(tmp_path)
    bindings = body["data_bindings"]
    bindings["pod.basis"]["metadata"]["states"][0]["unit"] = "C"
    forbid_numeric(monkeypatch)
    with pytest.raises(ValueError):
        load_projection_inputs(bindings["pod.source"], bindings["pod.basis"])
