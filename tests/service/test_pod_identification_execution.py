"""Tiny pinned NPZ trajectories, three training transitions; no public service."""

import copy

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_identification_execution import identify_from_artifacts
from tests.models.test_pod_identification import trajectory


def sources(tmp_path):
    states = [{"name": "x0", "unit": "K"}, {"name": "x1", "unit": "K"}]
    axes = {"states": states, "controls": [{"name": "u", "unit": "W"}], "outputs": [{"name": "y", "unit": "K"}]}

    def save(name, arrays, metadata):
        path = tmp_path / (name + ".npz")
        np.savez(path, **arrays)
        return ArtifactRef.from_local_file(name, path, kind="dataset", format="npz", metadata=metadata).to_dict()

    basis = save("basis", {"basis": np.array([[1.], [0.]]), "mean": np.array([3., -2.])},
                 {"contract_id": "pod-identification-basis-v1", "coordinate_frame": "grid", "states": states,
                  "fit_group_ids": ["experiment-train"]})
    refs = []
    for role, initial in (("training", 1), ("evaluation", 8)):
        refs.append(save(role, trajectory(initial, [0, 2, -1]),
            {"contract_id": "pod-identification-trajectory-v1", "coordinate_frame": "grid", **copy.deepcopy(axes),
             "group_id": "experiment-train" if role == "training" else "experiment-test", "role": role,
             "time_unit": "s", "control_hold": "zero_order", "output_alignment": "interval_start"}))
    return basis, [refs[0]], [refs[1]]


def test_pinned_fit_and_heldout_evaluation(tmp_path):
    values = sources(tmp_path)
    model, report = identify_from_artifacts(*values, sample_period_seconds=.25)
    assert report["fit"]["transition_count"] == 3
    assert report["estimated_work"] == 77
    assert report["evaluation"][0]["metrics"]["output_error"]["rmse_per_coordinate"][0] < 1e-12
    assert report["fit"]["identity_sha256"] == model.identity_sha256
    assert report["coordinates"]["controls"][0]["unit"] == "W"


@pytest.mark.parametrize("fault", ["same_group", "basis_leak", "unknown_basis", "units", "role", "bytes", "duplicate"])
def test_invalid_or_leaking_sources_rejected_before_fit(tmp_path, monkeypatch, fault):
    basis, train, test = sources(tmp_path)
    if fault == "same_group":
        test[0]["metadata"]["group_id"] = train[0]["metadata"]["group_id"]
    elif fault == "basis_leak":
        basis["metadata"]["fit_group_ids"].append("experiment-test")
    elif fault == "unknown_basis":
        basis["metadata"]["fit_group_ids"] = []
    elif fault == "units":
        test[0]["metadata"]["controls"][0]["unit"] = "kW"
    elif fault == "role":
        test[0]["metadata"]["role"] = "training"
    elif fault == "bytes":
        (tmp_path / "training.npz").write_bytes(b"changed")
    else:
        test[0]["checksum"] = train[0]["checksum"]

    def forbidden(*args, **kwargs):
        pytest.fail("invalid sources must be rejected before fitting")

    monkeypatch.setattr("dsnnml.service.pod_identification_execution.identify_pod_dynamics", forbidden)
    with pytest.raises(ValueError):
        identify_from_artifacts(basis, train, test, sample_period_seconds=.25)


def test_repacked_numeric_duplicate_rejected(tmp_path):
    basis, train, test = sources(tmp_path)
    # Different file bytes and artifact ID, same numeric trajectory.
    arrays = trajectory(1, [0, 2, -1])
    np.savez(tmp_path / "evaluation.npz", **dict(reversed(list(arrays.items()))))
    test[0] = ArtifactRef.from_local_file("evaluation", tmp_path / "evaluation.npz", kind="dataset", format="npz",
                                         metadata=test[0]["metadata"]).to_dict()
    assert test[0]["checksum"] != train[0]["checksum"]
    with pytest.raises(ValueError, match="数值轨迹重复"):
        identify_from_artifacts(basis, train, test, sample_period_seconds=.25)


@pytest.mark.parametrize("fault", ["evaluation_time", "evaluation_shape", "aggregate_budget"])
def test_whole_request_preflight_precedes_fit(tmp_path, monkeypatch, fault):
    basis, train, test = sources(tmp_path)
    if fault == "aggregate_budget":
        # Tiny request: fit/basis=55, evaluation=22, combined=77 estimated
        # units. Exercise the aggregate limit without a stress workload.
        monkeypatch.setattr("dsnnml.service.pod_identification_execution.TOTAL_ESTIMATED_WORK_LIMIT", 60)
    else:
        arrays = trajectory(8, [0, 2, -1])
        if fault == "evaluation_time":
            arrays["times_seconds"][1] += .01
        else:
            arrays["outputs"] = arrays["outputs"][:-1]
        path = tmp_path / "evaluation.npz"
        np.savez(path, **arrays)
        test[0] = ArtifactRef.from_local_file("evaluation", path, kind="dataset", format="npz",
                                             metadata=test[0]["metadata"]).to_dict()

    def forbidden(*args, **kwargs):
        pytest.fail("whole-request validation must precede fitting")

    monkeypatch.setattr("dsnnml.service.pod_identification_execution.identify_pod_dynamics", forbidden)
    with pytest.raises(ValueError):
        identify_from_artifacts(basis, train, test, sample_period_seconds=.25)
