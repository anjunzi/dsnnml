"""Internal pinned numerical prerequisites; evaluation never enters design SVD."""

import copy
import json

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_identification_execution import inspect_identification_from_artifacts
from tests.models.test_pod_identification_inspection import forbid_fit
from tests.service.test_pod_identification_execution import sources


def test_fixed_sources_preserved_and_only_training_is_analyzed(tmp_path, monkeypatch):
    values = sources(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    declaration = copy.deepcopy(values)
    forbid_fit(monkeypatch)
    report = inspect_identification_from_artifacts(*values, sample_period_seconds=.25)
    assert report["contract"] == "pod-identification-numerical-inspection-v1"
    assert report["design"]["transition_count"] == 3
    assert report["design"]["design_rank"] == 3
    assert report["estimated_work"] == 77 and report["cross_file_consistency_verified"]
    assert not report["training_performed"] and not report["full_execution_verified"]
    assert len(report["evaluation"]) == 1
    assert report["basis"]["checksum"] == values[0]["checksum"]
    json.dumps(report, allow_nan=False)
    assert values == declaration
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    evaluation = values[2][0]
    with np.load(ArtifactRef.from_value(evaluation).local_path(), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["controls"][:] = 0  # Invalid as training excitation, valid held-out reference.
    arrays["outputs"][:] = -100
    path = tmp_path / "heldout-changed.npz"
    np.savez(path, **arrays)
    changed = ArtifactRef.from_local_file("changed", path, kind="dataset", format="npz",
        version=evaluation["version"], metadata=evaluation["metadata"]).to_dict()
    new_report = inspect_identification_from_artifacts(values[0], values[1], [changed], sample_period_seconds=.25)
    assert new_report["design"] == report["design"]
    assert new_report["evaluation"] != report["evaluation"]


@pytest.mark.parametrize("fault", ["group", "digest", "budget"])
def test_whole_order_rejection_precedes_numerical_decomposition(tmp_path, monkeypatch, fault):
    basis, training, evaluation = sources(tmp_path)
    if fault == "group":
        evaluation[0]["metadata"]["group_id"] = training[0]["metadata"]["group_id"]
    elif fault == "digest":
        basis["checksum"] = "sha256:" + "0" * 64
    else:
        monkeypatch.setattr("dsnnml.service.pod_identification_execution.TOTAL_ESTIMATED_WORK_LIMIT", 76)
    forbid_fit(monkeypatch)
    monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: pytest.fail("whole-input check first"))
    with pytest.raises(ValueError):
        inspect_identification_from_artifacts(basis, training, evaluation, sample_period_seconds=.25)


def test_training_deficiency_rejected_despite_valid_file_and_whole_input_checks(tmp_path, monkeypatch):
    from dsnnml.service.pod_identification_execution import load_identification_inputs

    basis, training, evaluation = sources(tmp_path)
    ref = training[0]
    with np.load(ArtifactRef.from_value(ref).local_path(), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["controls"][:] = 1
    path = tmp_path / "rank-deficient.npz"
    np.savez(path, **arrays)
    training = [ArtifactRef.from_local_file("rank-deficient", path, kind="dataset", format="npz",
        version=ref["version"], metadata=ref["metadata"]).to_dict()]
    assert load_identification_inputs(basis, training, evaluation, sample_period_seconds=.25)
    forbid_fit(monkeypatch)
    with pytest.raises(ValueError, match="病态"):
        inspect_identification_from_artifacts(basis, training, evaluation, sample_period_seconds=.25)
