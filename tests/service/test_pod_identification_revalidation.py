"""Pinned package/source validation; tiny CPU data, no service or new fit."""

import hashlib
import io
import json
import subprocess
import zipfile
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction.pod_identification_artifact import build_identification_artifact
from dsnnml.service import pod_identification_execution
from dsnnml.service import pod_projection_worker as worker
from tests.models.test_pod_identification import trajectory
from tests.service.test_pod_identification_execution import sources


def test_completed_package_verified_against_sources_without_refitting(tmp_path, monkeypatch):
    values = sources(tmp_path)
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=.25)
    raw = build_identification_artifact(model, report)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}

    def forbidden(*args, **kwargs):
        raise AssertionError("verification must not solve or refit")

    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr(np.linalg, "solve", forbidden)
    result = pod_identification_execution.verify_identification_from_artifacts(
        raw, *values, expected_sha256=hashlib.sha256(raw).hexdigest(), sample_period_seconds=.25)
    assert result["training_performed"] is False
    assert result["model_identity_sha256"] == model.identity_sha256
    assert result["training_trajectory_count"] == result["evaluation_trajectory_count"] == 1
    assert result["fit_state_verified"] is True
    assert result["evaluation_verified"] is True
    assert result["recovery_authorized"] is False
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def rewrite_package(raw, change):
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(entries["manifest.json"])
    change(manifest, entries)
    entries["manifest.json"] = json.dumps(manifest, sort_keys=True, ensure_ascii=False,
                                          allow_nan=False, separators=(",", ":")).encode()
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return stream.getvalue()


def verify(raw, values):
    return pod_identification_execution.verify_identification_from_artifacts(
        raw, *values, expected_sha256=hashlib.sha256(raw).hexdigest(), sample_period_seconds=.25)


def test_negative_fit_error_is_not_allowed_by_numeric_tolerance(tmp_path):
    values = sources(tmp_path)
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=.25)
    raw = build_identification_artifact(model, report)

    def corrupt(manifest, entries):
        manifest["report"]["fit"]["coefficient_rmse"] = [-1e-14]

    with pytest.raises(ValueError):
        verify(rewrite_package(raw, corrupt), values)


@pytest.mark.parametrize("fault", ["operator", "signed_operator", "fit_count", "fit_condition",
    "fit_error", "evaluation_error", "evaluation_relative", "negative_evaluation", "basis_source",
    "training_source", "evaluation_source", "split", "work", "period", "projection_residual", "mixed_bool"])
def test_resigned_package_is_not_proof_of_valid_fitted_state(tmp_path, fault):
    values = sources(tmp_path)
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=.25)
    raw = build_identification_artifact(model, report)

    def corrupt(manifest, entries):
        fit = manifest["report"]["fit"]
        evaluation = manifest["report"]["evaluation"][0]
        if fault in {"operator", "signed_operator"}:
            entries["A.bin"] = np.array([[.9]], dtype="<f8").tobytes()
            manifest["arrays"]["A"]["sha256"] = hashlib.sha256(entries["A.bin"]).hexdigest()
            if fault == "signed_operator":
                # Attacker recomputes every declared identity, not only ZIP SHA.
                # The wrong .9 dynamics still must fail the numerical check.
                digest = hashlib.sha256(json.dumps({"contract": "pod-discrete-affine-identification-v1", "dt": .25},
                                                   sort_keys=True).encode())
                train = trajectory(1, [0, 2, -1])
                arrays = [np.array([[1.], [0.]]), np.array([3., -2.]),
                          train["states"], train["controls"], train["outputs"]]
                for name in ("basis", "mean", "A", "B", "drift", "C", "D", "output_offset"):
                    arrays.append(np.frombuffer(entries[name + ".bin"], dtype="<f8").reshape(
                        manifest["arrays"][name]["shape"]))
                for array in arrays:
                    digest.update(json.dumps(list(array.shape)).encode())
                    digest.update(array.astype("<f8").tobytes())
                identity = digest.hexdigest()
                manifest["identification_identity_sha256"] = fit["identity_sha256"] = identity
                evaluation["metrics"]["identification_identity_sha256"] = identity
        elif fault == "fit_count":
            fit["transition_count"] += 1
        elif fault == "fit_condition":
            fit["scaled_condition_number"] *= 2
        elif fault == "fit_error":
            fit["output_rmse"] = [1.]
        elif fault == "evaluation_error":
            evaluation["metrics"]["output_error"]["rmse_per_coordinate"] = [1.]
        elif fault == "evaluation_relative":
            evaluation["metrics"]["output_error"]["relative_l2_per_coordinate"] = [.1]
        elif fault == "negative_evaluation":
            evaluation["metrics"]["output_error"]["max_abs_per_coordinate"] = [-1e-14]
        elif fault == "basis_source":
            manifest["report"]["basis"]["version"] = "other"
        elif fault == "training_source":
            manifest["report"]["training"][0]["version"] = "other"
        elif fault == "evaluation_source":
            evaluation["source"]["version"] = "other"
        elif fault == "split":
            manifest["report"]["split_status"] = "unknown"
        elif fault == "work":
            manifest["report"]["estimated_work"] += 1
        elif fault == "period":
            manifest["sample_period_seconds"] = fit["sample_period_seconds"] = .5
        elif fault == "mixed_bool":
            evaluation["metrics"]["initial_projection_residual"] = [False, 0]
        else:
            evaluation["metrics"]["initial_projection_residual"] = [1., 0.]

    message = "最小二乘残差" if fault == "signed_operator" else None
    with pytest.raises(ValueError, match=message):
        verify(rewrite_package(raw, corrupt), values)


def test_noisy_overdetermined_fit_and_small_output_units_are_verified(tmp_path, monkeypatch):
    values = sources(tmp_path)
    for role, refs, initial, controls in (("training", values[1], 1, [0, 2, -1, 3, -2, 1]),
                                        ("evaluation", values[2], 8, [0, 2, -1])):
        data = trajectory(initial, controls)
        if role == "training":
            data["outputs"][:, 0] += np.array([.03, -.02, .01, -.01, .04, -.03])
        data["controls"] *= 1e12
        data["outputs"] *= 1e-12
        path = tmp_path / (role + ".npz")
        np.savez(path, **data)
        refs[0] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz",
                                             metadata=refs[0]["metadata"]).to_dict()
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=.25)
    assert 1e-15 < report["fit"]["output_rmse"][0] < 1e-12
    raw = build_identification_artifact(model, report)

    def forbidden(*args, **kwargs):
        raise AssertionError("verification must not refit noisy data")

    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    assert verify(raw, values)["fit_state_verified"] is True

    def corrupt(manifest, entries):
        manifest["report"]["fit"]["output_rmse"] = [0.]

    with pytest.raises(ValueError):
        verify(rewrite_package(raw, corrupt), values)


def test_bounded_worker_verifies_without_fitting_or_parent_numerics(tmp_path, monkeypatch):
    values = sources(tmp_path)
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=.25)
    path = tmp_path / "model.zip"
    path.write_bytes(build_identification_artifact(model, report))
    artifact = ArtifactRef.from_local_file("model", path, kind="model", format="zip").to_dict()
    original_run, roots = worker.subprocess.run, []

    def guarded(command, **kwargs):
        from pathlib import Path

        assert kwargs["timeout"] == 30
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        roots.append(Path(command[-1]))
        patched = list(command)
        patched[2] = (
            "import onnx\nimport numpy as np\n"
            "def forbidden(*args, **kwargs):\n    raise AssertionError('no fitting in verification')\n"
            "np.linalg.lstsq = forbidden\nnp.linalg.solve = forbidden\n"
            "from dsnnml.service.pod_projection_worker import main\nmain()\n")
        return original_run(patched, **kwargs)

    def forbidden(*args, **kwargs):
        raise AssertionError("parent must not decompose")

    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(worker.subprocess, "run", guarded)
    monkeypatch.setattr(np.linalg, "svd", forbidden)
    result = worker.verify_identification_isolated(artifact, *values, sample_period_seconds=.25)
    assert result["model_identity_sha256"] == model.identity_sha256
    assert result["training_performed"] is result["recovery_authorized"] is False
    assert len(roots) == 1 and not roots[0].exists()
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("fault", ["timeout", "crash", "source_changed", "package_changed", "extra",
    "bool_count", "integer_false", "identity", "source_version", "oversized_report"])
def test_worker_failure_or_stale_evidence_rejected_and_slot_released(tmp_path, monkeypatch, fault):
    from dsnnml.service.pod_identification_state import inspect_state

    basis, training, evaluation = sources(tmp_path)
    model, report = pod_identification_execution.identify_from_artifacts(
        basis, training, evaluation, sample_period_seconds=.25)
    path = tmp_path / "model.zip"
    path.write_bytes(build_identification_artifact(model, report))
    artifact = ArtifactRef.from_local_file("model", path, kind="model", format="zip").to_dict()
    body = dict(artifact=artifact, basis=basis, training=training, evaluation=evaluation, sample_period_seconds=.25)
    evidence = inspect_state(body)
    roots = []

    def failed(command, **kwargs):
        root = Path(command[-1])
        roots.append(root)
        if fault == "timeout":
            raise subprocess.TimeoutExpired("injected", 30)
        if fault == "crash":
            return subprocess.CompletedProcess(command, 1)
        if fault == "source_changed":
            (tmp_path / "training.npz").write_bytes(b"changed")
        elif fault == "package_changed":
            path.write_bytes(b"changed")
        elif fault == "extra":
            evidence["run_id"] = "not-created"
        elif fault == "bool_count":
            evidence["training_trajectory_count"] = True
        elif fault == "integer_false":
            evidence["training_performed"] = 0
        elif fault == "identity":
            evidence["model_identity_sha256"] = "invalid"
        elif fault == "source_version":
            evidence["source_identities"]["training"][0]["version"] = "other"
        if fault == "oversized_report":
            (root / "report.json").write_bytes(b"x" * (worker.MAX_JSON_BYTES + 1))
        else:
            (root / "report.json").write_text(json.dumps(evidence), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(worker.subprocess, "run", failed)
    with pytest.raises(worker.ProjectionEvaluationError) as error:
        worker.verify_identification_isolated(**body)
    suffix = "TIMEOUT" if fault == "timeout" else "INVALID"
    assert error.value.code == "POD_IDENTIFICATION_VERIFICATION_" + suffix
    assert len(roots) == 1 and not roots[0].exists()
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


def test_one_second_period_does_not_accept_boolean_fit_report(tmp_path):
    values = sources(tmp_path)
    for role, refs, initial in (("training", values[1], 1), ("evaluation", values[2], 8)):
        data = trajectory(initial, [0, 2, -1])
        data["times_seconds"] *= 4
        path = tmp_path / (role + ".npz")
        np.savez(path, **data)
        refs[0] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz",
                                             metadata=refs[0]["metadata"]).to_dict()
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=1.)
    raw = build_identification_artifact(model, report)

    def corrupt(manifest, entries):
        manifest["report"]["fit"]["sample_period_seconds"] = True

    changed = rewrite_package(raw, corrupt)
    with pytest.raises(ValueError):
        pod_identification_execution.verify_identification_from_artifacts(changed, *values,
            expected_sha256=hashlib.sha256(changed).hexdigest(), sample_period_seconds=1.)


@pytest.mark.parametrize("reported_period", [True, 1, 1.0], ids=["boolean", "integer", "float"])
def test_one_second_period_rejects_boolean_worker_report(tmp_path, monkeypatch, reported_period):
    """A valid package does not excuse malformed outer process evidence."""
    values = sources(tmp_path)
    for role, refs, initial in (("training", values[1], 1), ("evaluation", values[2], 8)):
        data = trajectory(initial, [0, 2, -1])
        data["times_seconds"] *= 4
        path = tmp_path / (role + ".npz")
        np.savez(path, **data)
        refs[0] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz",
                                             metadata=refs[0]["metadata"]).to_dict()
    model, report = pod_identification_execution.identify_from_artifacts(*values, sample_period_seconds=1.)
    artifact_path = tmp_path / "model.zip"
    artifact_path.write_bytes(build_identification_artifact(model, report))
    artifact = ArtifactRef.from_local_file("model", artifact_path, kind="model", format="zip").to_dict()
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original_run = worker.subprocess.run
    roots = []

    def changed_report(command, **kwargs):
        result = original_run(command, **kwargs)
        assert result.returncode == 0
        root = Path(command[-1])
        roots.append(root)
        path = root / "report.json"
        evidence = json.loads(path.read_bytes())
        assert type(evidence["sample_period_seconds"]) is float
        assert evidence["sample_period_seconds"] == 1.
        evidence["sample_period_seconds"] = reported_period
        path.write_text(json.dumps(evidence), encoding="utf-8")
        return result

    monkeypatch.setattr(worker.subprocess, "run", changed_report)
    if type(reported_period) is bool:
        with pytest.raises(worker.ProjectionEvaluationError) as error:
            worker.verify_identification_isolated(artifact, *values, sample_period_seconds=1.)
        assert error.value.code == "POD_IDENTIFICATION_VERIFICATION_INVALID"
    else:
        actual = worker.verify_identification_isolated(artifact, *values, sample_period_seconds=1.)
        assert actual["model_identity_sha256"] == model.identity_sha256
        assert actual["training_performed"] is actual["recovery_authorized"] is False
    assert len(roots) == 1 and not roots[0].exists()
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()
