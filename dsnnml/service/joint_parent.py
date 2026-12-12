"""Read one pinned successful Joint Run without training or changing its files."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.joint_incremental import _profile, validate_frozen_joint_recipe
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.joint_parent_contract import joint_parent_contract
from dsnnml.service.joint_snapshot import validate_joint_snapshot
from dsnnml.service.parent_snapshot import (
    MAX_SNAPSHOT_BYTES,
    _stage_snapshot_location,
    decode_snapshot_bytes,
)
from dsnnml.training.temporal_candidate_resume import parent_identity
from dsnnml.training.temporal_field_artifact import JOINT_CANDIDATE_SCHEMA


@dataclass(frozen=True)
class JointParent:
    fit: object
    evidence: dict
    budget: dict
    incremental: dict
    recipe: dict
    identity: str


def read_joint_parent(workspace, candidate_recipe, *, check=lambda: None, read_guard=None):
    """Use only a different sibling Run of a service-supplied workspace.

    Both artifacts must belong to the same completed Joint stage. Saved status,
    order, stage, hashes, recipe and numerical evidence are checked again before
    returning. No arbitrary paths, global lookup or loose-file fallback.

    This is not HTTP admission or an atomic filesystem transaction. Callers must
    still check authoritative job state, new data, device and execution budget;
    public numerical previews must retain bounded subprocess isolation.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    guard = read_guard or require_independent_path
    observed_paths = set()

    def path_guard(path):
        guard(path)
        observed_paths.add(path)

    _, spec = _profile(candidate_recipe, candidate=True)
    root = Path(workspace).absolute()
    parent = root.parent / spec["parent_job_id"]
    if (".." in root.parts or root.resolve() != root or parent.resolve() != parent
            or root == parent):
        raise ValueError("joint parent must be a different owned sibling Run")

    def read(path, limit=8 * 1024 * 1024):
        check()
        return _read_file(path, limit, missing_code="PARENT_ARTIFACT_MISSING", read_guard=path_guard)

    status_raw, order_raw = read(parent / "status.json"), read(parent / "order.json")
    status, order = json.loads(status_raw), json.loads(order_raw)
    if (not isinstance(status, dict) or status.get("job_id") != spec["parent_job_id"]
            or status.get("status") != "succeeded" or not isinstance(order, dict)):
        raise ValueError("joint parent must be a saved successful Run with a recipe")
    recipe = order.get("recipe_snapshot")
    _, inherited_spec, expected_fp = joint_parent_contract(status, order)
    profile, budget, _ = validate_frozen_joint_recipe(recipe, candidate_recipe)
    node = profile.graph.nodes[0]

    def locations():
        check()
        native = _stage_snapshot_location(parent, "JointTemporalField", "checkpoint", spec, read_guard=path_guard)
        model = _stage_snapshot_location(parent, "JointTemporalField", "model",
            {"checkpoint_sha256": spec["model_sha256"]}, read_guard=path_guard)
        manifest = native[2]
        if (manifest != model[2] or manifest["node_id"] != node.node_id
                or manifest["stage_id"] != profile.stage_id("JointTemporalField")
                or not isinstance(manifest.get("execution_fingerprint"), str)
                or not re.fullmatch("[0-9a-f]{64}", manifest["execution_fingerprint"])
                or expected_fp is not None and manifest["execution_fingerprint"] != expected_fp):
            raise ValueError("joint native and ONNX must share the pinned completed recipe stage")
        return native, model

    def artifact(location, digest):
        raw = read(location[0], MAX_SNAPSHOT_BYTES)
        if len(raw) != location[1] or hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("joint parent artifact size or SHA-256 mismatch")
        return raw

    native, model = locations()
    artifact(model, spec["model_sha256"])
    payload = decode_snapshot_bytes(artifact(native, spec["checkpoint_sha256"]))
    expected_schema = JOINT_CANDIDATE_SCHEMA if inherited_spec is not None else "joint-temporal-final-v1"
    if not isinstance(payload, dict) or payload.get("schema") != expected_schema:
        raise ValueError("joint parent snapshot schema must match its owned ordinary/candidate recipe")
    check()
    fit = validate_joint_snapshot(payload, node_id=node.node_id,
        execution_fingerprint=native[2]["execution_fingerprint"], check=check)
    evidence = payload["training_evidence"]
    _match_recipe(fit, evidence, node.parameters)
    outputs = native[2].get("output_artifacts")
    if not isinstance(outputs, dict) or set(outputs) != {"predictions"}:
        raise ValueError("joint completed stage requires its predictions artifact")
    ref = ArtifactRef.from_value(outputs["predictions"])
    expected = {"execution_shape": "joint_temporal_v1", "node_id": node.node_id,
        "execution_fingerprint": native[2]["execution_fingerprint"],
        "source_identity": fit.source_identity, "basis_identity": fit.basis_identity}
    if (ref.kind != "model" or ref.format != "onnx" or ref.checksum != "sha256:" + spec["model_sha256"]
            or ref.uri != model[0].as_uri()
            or any(ref.metadata.get(key) != value for key, value in expected.items())):
        raise ValueError("joint prediction artifact identity differs from its native snapshot")
    if inherited_spec is not None:
        _match_lineage(ref.metadata, inherited_spec, evidence, order["order_id"])
    identity = parent_identity(fit, evidence)  # Includes both networks and every frozen buffer.
    if read(parent / "status.json") != status_raw or read(parent / "order.json") != order_raw:
        raise ValueError("joint parent status or recipe changed during reading")
    if locations() != (native, model):
        raise ValueError("joint parent stage changed during reading")
    artifact(native, spec["checkpoint_sha256"])
    artifact(model, spec["model_sha256"])
    check()
    for path in observed_paths:
        guard(path)
    return JointParent(fit, evidence, budget, spec, profile.graph.to_dict(), identity)


def _match_lineage(metadata, spec, evidence, candidate_id):
    """Bind immediate service ancestry to the strict snapshot, without traversal."""
    lineage = metadata.get("incremental")
    keys = set(spec) | {"parent_identity", "parent_dataset_fingerprint", "candidate_dataset_fingerprint",
                        "normalization_policy", "pod_policy", "auto_publish"}
    if (metadata.get("candidate_id") != candidate_id or not isinstance(lineage, dict) or set(lineage) != keys
            or any(lineage.get(key) != value for key, value in spec.items())
            or lineage["parent_identity"] != evidence["frozen_parent"]["parent_identity"]
            or lineage["candidate_dataset_fingerprint"] != evidence["dataset_fingerprint"]
            or lineage["normalization_policy"] != evidence["normalization_policy"]
            or lineage["pod_policy"] != "frozen_parent_basis_and_mean" or lineage["auto_publish"] is not False):
        raise ValueError("joint candidate parent lineage differs from its order or numerical evidence")
    fingerprint = lineage["parent_dataset_fingerprint"]
    current = evidence["dataset_fingerprint"]
    if (not isinstance(fingerprint, dict) or set(fingerprint) != set(current)
            or fingerprint.get("kind") != current["kind"]
            or any(not isinstance(fingerprint[key], str) or not re.fullmatch("[0-9a-f]{64}", fingerprint[key])
                   for key in ("sha256", "training_sha256", "split_sha256"))
            or fingerprint["training_sha256"] == current["training_sha256"]):
        raise ValueError("joint candidate parent requires distinct direct-parent training observations")


def _match_recipe(fit, evidence, parameters):
    model, plans = fit.model, evidence["window_plans"]
    count = plans["test"]["stop"]
    train_stop = int(count * parameters.get("train_fraction", .7))
    validation_stop = train_stop + int(count * parameters.get("validation_fraction", .15))
    if (list(fit.point_ids) != parameters["point_ids"] or list(fit.field_variables) != parameters["field_variables"]
            or model.sequence_length != parameters["sequence_length"]
            or plans["train"]["stride"] != parameters.get("stride", 1)
            or plans["train"]["stop"] != train_stop or plans["validation"]["stop"] != validation_stop
            or list(model.network.config.hidden_dims) != parameters.get("hidden_dims", [16])
            or model.network.config.dropout != parameters.get("dropout", 0.)
            or model.decoder_hidden != parameters.get("decoder_hidden", 16)
            or (parameters.get("n_modes") is not None and model.pod.config.n_modes != parameters["n_modes"])
            or len(fit.history) != parameters.get("epochs", 4)):
        raise ValueError("joint parent numerical state disagrees with its original recipe")
