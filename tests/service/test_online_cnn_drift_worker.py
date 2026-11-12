import copy

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.online_cnn_drift import bind_cnn_drift, verify_binding_report
from dsnnml.service.online_drift import _digest
from dsnnml.service.pod_projection_worker import bind_cnn_drift_isolated
from tests.service.test_online_cnn_drift import request


def test_real_child_matches_direct_and_parent_recheck(tmp_path):
    body = request(tmp_path)
    expected = bind_cnn_drift(**body, workspace=tmp_path)
    assert bind_cnn_drift_isolated(body) == expected
    assert verify_binding_report(body, expected) == expected


@pytest.mark.parametrize("field,value", [("parent_ownership_verified", True), ("execution_authorized", True),
    ("numeric_input_binding_verified", 1), ("feature_mapping", []), ("reference_split", "test"),
    ("parameters_sha256", "bad"), ("request_sha256", "bad")])
def test_forged_outer_evidence_rejected_even_with_digest(tmp_path, field, value):
    body = request(tmp_path)
    report = bind_cnn_drift(**body, workspace=tmp_path)
    report[field] = copy.deepcopy(value)
    report.pop("binding_identity_sha256")
    report["binding_identity_sha256"] = _digest(report)
    with pytest.raises(ValueError):
        verify_binding_report(body, report)


@pytest.mark.parametrize("role", ["inputs", "reference_data"])
def test_sources_rehashed_after_child(tmp_path, role):
    body = request(tmp_path)
    report = bind_cnn_drift(**body, workspace=tmp_path)
    ArtifactRef.from_value(body[role]).local_path().write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_binding_report(body, report)


def test_parent_selects_saved_sources_and_rejects_change(tmp_path, monkeypatch):
    from dsnnml.service import online_parent_drift as parent
    from dsnnml.service.candidate_parent import CandidateParentError

    body = request(tmp_path)
    order = {"recipe_snapshot": {"nodes": [{"node_id": "cnn", "parameters": body["parameters"]}]},
             "data_bindings": {"cnn.training_data": body["reference_data"]}}
    monkeypatch.setattr(parent, "_snapshot", lambda *a: {"job_id": "parent", "model_sha256": "fixed"})
    monkeypatch.setattr(parent, "_saved_order", lambda *a: (copy.deepcopy(order), copy.deepcopy(order["recipe_snapshot"]["nodes"][0])))
    def worker(actual):
        assert actual == body
        return bind_cnn_drift(**actual, workspace=tmp_path)
    monkeypatch.setattr(parent, "bind_cnn_drift_isolated", worker)
    submitted = {key: body[key] for key in ("drift", "inputs", "feature_mapping")}
    report = parent.assess_parent_drift(object(), "parent", submitted)
    assert report["parent_binding"]["verified"] and not report["execution_authorized"]
    assert not report["binding_report"]["parent_ownership_verified"]
    with pytest.raises(CandidateParentError):
        parent.assess_parent_drift(object(), "parent", dict(submitted, reference_data=body["reference_data"]))
    calls = iter([{"job_id": "parent", "model_sha256": "fixed"}, {"job_id": "parent", "model_sha256": "changed"}])
    monkeypatch.setattr(parent, "_snapshot", lambda *a: next(calls))
    with pytest.raises(CandidateParentError, match="变化"):
        parent.assess_parent_drift(object(), "parent", submitted)
