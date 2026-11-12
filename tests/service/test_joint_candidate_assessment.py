"""Joint diagnostics use real ONNX, without changing training or public gates."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.service.candidate_validation import _validate
from dsnnml.service.joint_candidate_assessment import assess_joint_candidate
from dsnnml.service.joint_candidate_execution import execute_joint_candidate
from dsnnml.service.joint_parent import read_joint_parent
from dsnnml.service.schemas import CandidateValidation
from dsnnml.training.joint_candidate_identity import FROZEN_NORMALIZATION
from tests.service.test_joint_candidate_execution import context, progress, setup
from tests.service.test_joint_candidate_lifecycle import case, terminal  # noqa: F401
from tests.service.test_joint_candidate_validation import inputs
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.service.test_temporal_candidate_assessment import export
from tests.service.test_temporal_candidate_data import source
from tests.training.test_joint_candidate import same_state


def real_parent(parent, recipe, fit):
    """Replace identity-only fixture bytes with an actual exported Joint model."""
    raw = export(deepcopy(fit.model).eval())
    path, = (parent / "stages").glob("*.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    model = Path(manifest["artifacts"]["model"])
    model.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    manifest["artifact_integrity"]["model"].update(size_bytes=len(raw), sha256=digest)
    manifest["output_artifacts"]["predictions"]["checksum"] = "sha256:" + digest
    path.write_text(json.dumps(manifest), encoding="utf-8")
    recipe["nodes"][0]["parameters"]["incremental"]["model_sha256"] = digest
    return raw


def roles(root, adaptation):
    folder = root / "retention"
    folder.mkdir()
    retention, _ = source(folder)
    return {"retention_data": retention.to_dict(), "adaptation_data": deepcopy(adaptation)}


def test_preview_assessment_files_without_inference_or_optimizer(tmp_path, joint_case, monkeypatch):  # noqa: F811
    _, _, request = inputs(tmp_path, joint_case[2])
    request["body"]["assessment"] = roles(tmp_path, request["body"]["artifact"])
    before = file_bytes(tmp_path)

    def forbidden(*args, **kwargs):
        pytest.fail("file preview executed training/inference")

    monkeypatch.setattr(torch.optim.Adam, "__init__", forbidden)
    monkeypatch.setattr(torch.nn.LSTM, "forward", forbidden)
    import onnxruntime as ort

    monkeypatch.setattr(ort, "InferenceSession", forbidden)
    report = CandidateValidation(**_validate(request, tmp_path)).model_dump()
    assert report["eligible"] and report["assessment_status"] == "files_validated", report
    assert report["submission_status"] == "not_available"
    assert set(report["assessment_files"]) == {"retention_data", "adaptation_data"}
    assert all(value["test_samples"] == 3 for value in report["assessment_files"].values())
    assert "assessment_data_execution" in report["pending_checks"]
    assert before == file_bytes(tmp_path)


@pytest.mark.parametrize("fault,code", [
    ("roles", "CANDIDATE_CONFIGURATION_INVALID"), ("axes", "CANDIDATE_CONFIGURATION_INVALID"),
    ("version", "CANDIDATE_CONFIGURATION_INVALID"), ("contract", "CANDIDATE_CONFIGURATION_INVALID"),
    ("checksum", "CANDIDATE_RETENTION_DATA_INVALID"), ("interval", "CANDIDATE_RETENTION_DATA_INVALID"),
    ("nan", "CANDIDATE_RETENTION_DATA_INVALID"), ("adaptation", "CANDIDATE_ADAPTATION_DATA_INVALID"),
])
def test_invalid_assessment_fails_readonly_preview(tmp_path, joint_case, fault, code):  # noqa: F811
    from dsnnml.domain.artifacts import ArtifactRef

    _, _, request = inputs(tmp_path, joint_case[2])
    assessment = roles(tmp_path, request["body"]["artifact"])
    request["body"]["assessment"] = assessment
    ref = assessment["retention_data"]
    if fault == "roles":
        del assessment["adaptation_data"]
    elif fault == "axes":
        ref["metadata"]["point_ids"].reverse()
    elif fault == "version":
        del ref["metadata"]["dataset_version"]
    elif fault == "contract":
        ref["metadata"]["contract_id"] = "timeseries-supervised-v1"
    elif fault in {"checksum", "adaptation"}:
        assessment["adaptation_data" if fault == "adaptation" else "retention_data"]["checksum"] = "sha256:" + "0" * 64
    else:
        path = ArtifactRef.from_value(ref).local_path()
        with np.load(path) as data:
            times, fields = data["times"], data["snapshots"]
        if fault == "interval":
            times *= 2
        else:
            fields[-1] = float("nan")
        np.savez(path, times=times, snapshots=fields)
        ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    before = file_bytes(tmp_path)
    report = _validate(request, tmp_path)
    assert not report["eligible"] and report["issues"][0]["code"] == code, report
    assert str(tmp_path) not in json.dumps(report) and before == file_bytes(tmp_path)


@pytest.mark.parametrize("restored", [False, True])
def test_real_joint_same_model_metrics_and_no_refit(tmp_path, joint_case, monkeypatch, restored):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    if restored:
        # Keep old loose files present: only the current owned stage is valid.
        stage_path, = (parent / "stages").glob("*.json")
        stage = json.loads(stage_path.read_text(encoding="utf-8"))
        folder = parent / "restored/joint"
        folder.mkdir(parents=True)
        for key in ("checkpoint", "model"):
            original = Path(stage["artifacts"][key])
            path = folder / original.name
            path.write_bytes(original.read_bytes())
            stage["artifacts"][key] = str(path)
            stage["artifact_integrity"][key]["path"] = str(path)
        stage["output_artifacts"]["predictions"]["uri"] = Path(stage["artifacts"]["model"]).as_uri()
        stage_path.write_text(json.dumps(stage), encoding="utf-8")
    raw = real_parent(parent, recipe, joint_case[1])
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = roles(tmp_path, ref.to_dict())
    prepared = read_joint_parent(tmp_path / "candidate", recipe)
    from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
    from dsnnml.training.joint_temporal import data_parameters
    from dsnnml.training.temporal_field_training import evaluate_temporal_field

    with open_temporal_candidate_data(ref.to_dict(), data_parameters(recipe["nodes"][0]["parameters"])) as (_, data, _):
        expected = evaluate_temporal_field(prepared.fit, data)
    before, rng = file_bytes(parent), torch.get_rng_state().clone()

    def forbidden(*args, **kwargs):
        pytest.fail("assessment refit or trained")

    monkeypatch.setattr(type(prepared.fit.model.pod), "fit", forbidden)
    monkeypatch.setattr(torch.optim.Adam, "__init__", forbidden)
    monkeypatch.setattr(torch.nn.LSTM, "forward", forbidden)
    report = assess_joint_candidate(tmp_path / "candidate", recipe, prepared, raw)
    assert report["status"] == "review_required" and report["normalization_policy"] == FROZEN_NORMALIZATION
    assert report["parent_identity"] == prepared.identity and report["execution_shape"] == "joint_temporal_v1"
    for flag in ("auto_publish", "production_approved", "used_for_training_or_selection",
                 "recursive_rollout_assessed", "source_independence_verified"):
        assert report[flag] is False
    for dataset in report["datasets"].values():
        assert dataset["target_count"] == 3 and dataset["overlapping_histories"]
        assert dataset["parent_metrics"] == dataset["candidate_metrics"]
        assert dataset["comparison"]["pressure"]["rmse_increase"] == 0
    assert report["datasets"]["adaptation_data"]["parent_metrics"]["aggregate_mse"] == pytest.approx(
        expected["aggregate_mse"], rel=1e-5)
    assert before == file_bytes(parent) and torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("target", ["parent", "data"])
def test_changes_during_assessment_do_not_return_success(tmp_path, joint_case, target):  # noqa: F811
    from dsnnml.domain.artifacts import ArtifactRef

    parent, recipe, ref = setup(tmp_path, joint_case[2])
    raw = real_parent(parent, recipe, joint_case[1])
    assessment = roles(tmp_path, ref.to_dict())
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = assessment
    prepared = read_joint_parent(tmp_path / "candidate", recipe)
    changed = []

    def check(point):
        if not changed and point == ("temporal_assessment_complete" if target == "parent" else "temporal_assessment_prediction"):
            changed.append(True)
            if target == "parent":
                (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}), encoding="utf-8")
            else:
                path = ArtifactRef.from_value(assessment["retention_data"]).local_path()
                path.write_bytes(path.read_bytes() + b"changed")

    with pytest.raises(ValueError):
        assess_joint_candidate(tmp_path / "candidate", recipe, prepared, raw, check=check)
    assert changed


def test_assessment_failure_retries_delivery_without_retraining(tmp_path, joint_case, monkeypatch):  # noqa: F811
    import dsnnml.service.joint_candidate_assessment as module

    parent, recipe, ref = setup(tmp_path, joint_case[2])
    real_parent(parent, recipe, joint_case[1])
    baseline = execute_joint_candidate(context(tmp_path / "baseline", recipe, ref))
    expected = torch.load(baseline.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = roles(tmp_path, ref.to_dict())
    before = file_bytes(parent)
    compare = module.compare_temporal_models

    def fail(*args, **kwargs):
        raise RuntimeError("controlled assessment failure")

    monkeypatch.setattr(module, "compare_temporal_models", fail)
    with pytest.raises(RuntimeError, match="controlled assessment"):
        execute_joint_candidate(context(tmp_path / "failed", recipe, ref))
    assert progress(tmp_path / "failed")[3]["completed_epoch"] == 2
    assert not (tmp_path / "failed/card.json").exists()
    monkeypatch.setattr(module, "compare_temporal_models", compare)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("repeated final epoch update"))
    changed = deepcopy(recipe)
    changed["nodes"][0]["parameters"]["incremental"]["assessment"]["retention_data"]["metadata"]["dataset_version"] = "different"
    with pytest.raises(ValueError, match="binding"):
        execute_joint_candidate(context(tmp_path / "changed-assessment", changed, ref, source_id="failed"))
    result = execute_joint_candidate(context(tmp_path / "retry", recipe, ref, source_id="failed"))
    summary = result.outputs["summary"]
    assert summary["resumed_from_epoch"] == 2 and summary["resume_source_job_id"] == "failed"
    actual = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    same_state(actual["state_dict"], expected["state_dict"])
    assert actual["history"] == expected["history"]
    card = json.loads((tmp_path / "retry/card.json").read_text(encoding="utf-8"))
    assert card["evaluation"]["candidate_assessment"] == summary["candidate_assessment"]
    assert before == file_bytes(parent)


def test_real_preflight_and_spawn_deliver_assessment(case, joint_case):  # noqa: F811
    manager, order, parent = case
    recipe = order["recipe_snapshot"]
    real_parent(parent, recipe, joint_case[1])
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = roles(parent.parent,
        order["data_bindings"]["joint.training_data"])
    before = file_bytes(parent)
    initial, _, _ = manager._submit_joint_candidate_order(order)
    done = terminal(manager, initial["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    report = done["summary"]["candidate_assessment"]
    assert report["status"] == "review_required" and not report["production_approved"]
    assert set(report["datasets"]) == {"retention_data", "adaptation_data"}
    card = json.loads(manager.card_path(done["job_id"]).read_text(encoding="utf-8"))
    assert card["evaluation"]["candidate_assessment"] == report
    assert before == file_bytes(parent)
    with pytest.raises(ValueError):
        manager.submit_production_order(order=order)


def test_manager_assessment_failure_and_direct_epoch_retry(case, joint_case, monkeypatch):  # noqa: F811
    import dsnnml.service.joint_candidate_assessment as module
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
    from dsnnml.service.runner import DefaultJobRunner

    manager, order, parent = case
    recipe = order["recipe_snapshot"]
    real_parent(parent, recipe, joint_case[1])
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = roles(parent.parent,
        order["data_bindings"]["joint.training_data"])
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execute_joint_candidate))
    manager._runner = DefaultJobRunner(node_runners=registry)
    compare = module.compare_temporal_models

    def fail(*args, **kwargs):
        raise RuntimeError("controlled assessment failure")

    monkeypatch.setattr(module, "compare_temporal_models", fail)
    initial, _, _ = manager._submit_joint_candidate_order(order)
    failed = terminal(manager, initial["job_id"])
    assert failed["status"] == "failed" and "controlled assessment failure" in failed["error"]
    assert not manager.card_path(failed["job_id"]).exists()
    monkeypatch.setattr(module, "compare_temporal_models", compare)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("repeated final epoch update"))
    retry, _ = manager._retry_joint_candidate_order(failed["job_id"], idempotency_key="assessment")
    done = terminal(manager, retry["job_id"])
    assert done["status"] == "succeeded", done.get("error")
    assert done["summary"]["resumed_from_epoch"] == 2
    assert done["summary"]["resume_source_job_id"] == failed["job_id"]
    assert done["summary"]["candidate_assessment"]["status"] == "review_required"
    assert not done["summary"]["candidate_assessment"]["production_approved"]
