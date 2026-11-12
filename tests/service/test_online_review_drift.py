import copy

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.candidate_parent import CandidateParentError
from dsnnml.service.online_candidate_admission import recheck_reviewed_drift
from dsnnml.service.online_candidate_review import review_drift_evidence
from dsnnml.service.online_cnn_drift import bind_cnn_drift
from tests.service.test_online_cnn_drift import request
from tests.service.test_online_drift import replace


def review_body(root):
    binding = request(root)
    supplied = {k: binding[k] for k in ("drift", "inputs", "feature_mapping")}
    current = supplied["drift"]["current"]["metadata"]
    path = root / "observations.npz"
    np.savez(path, predictions=np.zeros((2, 1)), error_scales=np.ones(1), times_seconds=np.array([2, 3]))
    obs = ArtifactRef.from_local_file("obs", path, kind="dataset", format="npz", version="v1",
        metadata={k: copy.deepcopy(current[k]) for k in ("window_id", "sample_ids", "coordinate_frame", "time_origin", "time_unit")}).to_dict()
    return binding, {"input_drift": supplied, "cnn_inputs": copy.deepcopy(binding["inputs"]),
        "observation_namespace": "synthetic-fixture", "observation": {"observations": obs}}


def test_optional_evidence_and_same_window_forwarded(tmp_path, monkeypatch):
    from dsnnml.service import online_parent_drift

    assert review_drift_evidence(None, "id", {}) is None
    binding, body = review_body(tmp_path)
    def evaluate(manager, job_id, supplied):
        assert supplied == body["input_drift"]
        return bind_cnn_drift(**binding, workspace=tmp_path)
    monkeypatch.setattr(online_parent_drift, "assess_parent_drift", evaluate)
    assert review_drift_evidence(None, "id", body)["numeric_input_binding_verified"]


@pytest.mark.parametrize("fault", ["inputs", "ids", "window", "namespace", "origin", "times"])
def test_unrelated_drift_cannot_be_attached(tmp_path, monkeypatch, fault):
    from dsnnml.service import online_parent_drift

    _, body = review_body(tmp_path)
    if fault == "inputs":
        body["cnn_inputs"]["version"] = "different"
    elif fault == "namespace":
        body["observation_namespace"] = "other"
    elif fault == "times":
        body["observation"]["observations"] = replace(body["observation"]["observations"], times_seconds=np.array([2, 4]))
    else:
        key = {"ids": "sample_ids", "window": "window_id", "origin": "time_origin"}[fault]
        body["observation"]["observations"]["metadata"][key] = "wrong"
    monkeypatch.setattr(online_parent_drift, "assess_parent_drift", lambda *a: pytest.fail("mismatch dispatched"))
    with pytest.raises(ValueError):
        review_drift_evidence(None, "id", body)


@pytest.mark.parametrize("role", ["reference", "current", "inputs", "reference_data"])
def test_admission_rehashes_all_drift_sources(tmp_path, role):
    body = request(tmp_path)
    report = bind_cnn_drift(**body, workspace=tmp_path)
    recheck_reviewed_drift(body, report)
    ref = body["drift"][role] if role in ("reference", "current") else body[role]
    ArtifactRef.from_value(ref).local_path().write_bytes(b"changed")
    with pytest.raises(CandidateParentError) as caught:
        recheck_reviewed_drift(body, report)
    assert caught.value.code == "ONLINE_REVIEWED_DATA_CHANGED"


@pytest.mark.parametrize("code,status", [("BUSY", 503), ("TIMEOUT", 504)])
def test_review_preserves_drift_worker_status(monkeypatch, code, status):
    from types import SimpleNamespace

    from dsnnml.service import online_candidate_review
    from dsnnml.service.errors import ApiHTTPException
    from dsnnml.service.online_observation_api import candidate_review
    from dsnnml.service.pod_projection_worker import ProjectionEvaluationError

    def fail(*args):
        raise ProjectionEvaluationError("ONLINE_CNN_DRIFT_" + code, "private detail")
    monkeypatch.setattr(online_candidate_review, "review_candidate", fail)
    with pytest.raises(ApiHTTPException) as caught:
        candidate_review("parent", SimpleNamespace(model_dump=lambda: {}),
            SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(manager=None))))
    assert caught.value.status_code == status
