"""Authenticate Joint parent artifacts around the shared same-grid evaluator."""

import hashlib
from pathlib import Path

from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.joint_parent import read_joint_parent
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, _stage_snapshot_location
from dsnnml.service.temporal_candidate_assessment import compare_temporal_models
from dsnnml.training.joint_candidate_identity import FROZEN_NORMALIZATION
from dsnnml.training.joint_temporal import data_parameters


def assess_joint_candidate(workspace, recipe, prepared, candidate_model, *, check=lambda point: None):
    """No refitting/selection: compare fixed parent/candidate ONNX on test only.

    The parent ONNX must be owned by the same completed stage as the native
    snapshot, including restored stage locations. Never fall back to loose files.
    Rechecks detect changes; they are not a filesystem transaction or approval.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    spec = prepared.incremental

    def parent_unchanged():
        current = read_joint_parent(workspace, recipe, check=lambda: check("joint_assessment_parent"))
        if current.identity != prepared.identity or current.incremental != spec:
            raise ValueError("joint parent changed during assessment")

    parent_unchanged()
    root = Path(workspace).absolute().parent / spec["parent_job_id"]
    location = _stage_snapshot_location(root, "JointTemporalField", "model",
        {"checkpoint_sha256": spec["model_sha256"]}, read_guard=require_independent_path)
    check("joint_assessment_parent_onnx")
    raw = _read_file(location[0], MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING",
                     read_guard=require_independent_path)
    if len(raw) != location[1] or hashlib.sha256(raw).hexdigest() != spec["model_sha256"]:
        raise ValueError("joint assessment parent ONNX differs from pinned stage")
    report = compare_temporal_models(raw, candidate_model, spec["assessment"],
        data_parameters(prepared.recipe["nodes"][0]["parameters"]), parent_fit=prepared.fit, check=check)
    parent_unchanged()
    report.update(execution_shape="joint_temporal_v1", parent_identity=prepared.identity,
        parent_job_id=spec["parent_job_id"], parent_model_sha256=spec["model_sha256"],
        normalization_policy=FROZEN_NORMALIZATION)
    return report
