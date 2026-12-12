"""Owned FieldSurrogate stage binding, not public candidate admission."""

import hashlib
import json
import re
from pathlib import Path

from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.field_snapshot_reader import read_field_snapshot_details
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, _stage_snapshot_location


def read_field_parent_stage(parent, spec, graph, *, execution_fingerprint, check=lambda: None):
    """Ordinary-parent inference view; inherited producers require order identity."""
    result = read_field_parent_details(parent, spec, graph, execution_fingerprint=execution_fingerprint, check=check)
    return result.model, result.evidence


def read_field_parent_details(parent, spec, graph, *, execution_fingerprint, candidate_id=None, check=lambda: None,
                              read_guard=None):
    """Read a successful owned stage against an authenticated frozen recipe.

    The caller resolves the service-owned Run directory, authenticates its order
    and computes the expected execution fingerprint; none come from client paths.
    This binds artifacts, structure and completed budget, not new-data
    eligibility, ONNX numerical parity or public candidate admission.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    guard = require_independent_path if read_guard is None else read_guard
    observed = set()

    def path_guard(path):
        guard(path)
        observed.add(path)

    check()
    parent = Path(parent)
    path_guard(parent)
    if (not isinstance(spec, dict)
            or set(spec) != {"parent_job_id", "checkpoint_sha256", "model_sha256"}
            or not isinstance(spec["parent_job_id"], str) or parent.name != spec["parent_job_id"]
            or any(not isinstance(spec[key], str) or re.fullmatch("[0-9a-f]{64}", spec[key]) is None
                   for key in ("checkpoint_sha256", "model_sha256"))
            or not isinstance(execution_fingerprint, str)
            or re.fullmatch("[0-9a-f]{64}", execution_fingerprint) is None):
        raise ValueError("invalid FieldSurrogate parent identity")
    if len(graph.nodes) != 1 or graph.nodes[0].component != "FieldSurrogate":
        raise ValueError("FieldSurrogate parent requires the fixed single-component recipe")
    node = graph.nodes[0]
    if "hpo" in node.parameters or ("incremental" in node.parameters) != (candidate_id is not None):
        raise ValueError("FieldSurrogate producer kind/order identity mismatch or unsupported search")

    def binding():
        check()
        status_raw = _read_file(parent / "status.json", 8 * 1024 * 1024,
                                missing_code="PARENT_ARTIFACT_MISSING", read_guard=path_guard)
        status = json.loads(status_raw)
        if (not isinstance(status, dict) or status.get("job_id") != spec["parent_job_id"]
                or status.get("status") != "succeeded"):
            raise ValueError("FieldSurrogate parent Run must be succeeded")
        path, size, manifest = _stage_snapshot_location(parent, "FieldSurrogate", "checkpoint", spec, read_guard=path_guard)
        if manifest["node_id"] != node.node_id or manifest.get("execution_fingerprint") != execution_fingerprint:
            raise ValueError("FieldSurrogate stage differs from frozen recipe identity")
        path_guard(path)
        if path.stat().st_size != size:
            raise ValueError("FieldSurrogate native snapshot size mismatch")
        # Resolve the exported step model from the same owned stage; do not guess
        # a canonical filename because retry artifacts can have relocated paths.
        model_path, model_size, model_manifest = _stage_snapshot_location(
            parent, "FieldSurrogate", "onnx_step_model", {"checkpoint_sha256": spec["model_sha256"]}, read_guard=path_guard)
        if model_manifest != manifest:
            raise ValueError("FieldSurrogate stage changed while resolving artifacts")
        raw = _read_file(model_path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING", read_guard=path_guard)
        if len(raw) != model_size or hashlib.sha256(raw).hexdigest() != spec["model_sha256"]:
            raise ValueError("FieldSurrogate step model checksum or size mismatch")
        check()
        return status_raw, path, manifest

    before = binding()
    result = read_field_snapshot_details(before[1], sha256=spec["checkpoint_sha256"],
        node_id=node.node_id, execution_fingerprint=execution_fingerprint, expected_parameters=node.parameters,
        candidate_id=candidate_id, check=check, read_guard=path_guard)
    model, evidence = result.model, result.evidence
    parameters, config = node.parameters, model.config
    if (list(config.hidden_dims) != parameters.get("hidden_dims", [64, 32])
            or config.seq_len != parameters.get("seq_len", 16)
            or config.dropout != parameters.get("dropout", 0.1)
            or evidence["stride"] != parameters.get("stride", 1)
            or (parameters.get("n_modes") is not None and config.pod_modes != parameters["n_modes"])):
        raise ValueError("FieldSurrogate snapshot structure differs from frozen recipe")
    if binding() != before:
        raise ValueError("FieldSurrogate parent binding changed during read")
    check()
    for path in observed:
        guard(path)
    return result
