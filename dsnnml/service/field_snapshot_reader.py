"""Integrity-pinned FieldSurrogate snapshot reading, not parent admission.

Only service-owned paths and server-pinned hashes belong here. The caller must
authenticate the successful Run, frozen recipe and stage manifest separately.
Public previews must also retain timed-process isolation: a byte budget and
weights_only decoding are not a hard memory sandbox.
"""

import copy
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

from dsnnml.domain.incremental import validate_incremental
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.field_candidate_snapshot import validate_field_candidate_snapshot
from dsnnml.service.field_snapshot import validate_field_snapshot
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
from dsnnml.training.field_inherited_evidence import inherited_field_evidence


@dataclass(frozen=True)
class FieldSnapshotDetails:
    model: object
    evidence: dict
    root_fit: dict
    history: list

    @property
    def fit_report(self):
        return self.root_fit["fit_report"]


def read_field_snapshot_details(path, *, sha256, node_id, execution_fingerprint, expected_parameters=None,
                                candidate_id=None, check=lambda: None, read_guard=None):
    """Return an independent CPU model and evidence; never fit or restore training.

    Reads the bounded file twice so changes during decoding/validation fail
    closed. This does not authenticate a caller-provided path or digest, nor
    prove that the artifact remains unchanged after this function returns.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    guard = require_independent_path if read_guard is None else read_guard
    check()
    if (not isinstance(sha256, str) or re.fullmatch("[0-9a-f]{64}", sha256) is None
            or not isinstance(node_id, str) or not node_id or node_id.strip() != node_id
            or not isinstance(execution_fingerprint, str)
            or re.fullmatch("[0-9a-f]{64}", execution_fingerprint) is None):
        raise ValueError("invalid pinned FieldSurrogate snapshot identity")
    path = Path(path)

    def pinned_bytes():
        check()
        raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING", read_guard=guard)
        check()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError("FieldSurrogate snapshot checksum mismatch")
        return raw

    raw = pinned_bytes()
    payload = decode_snapshot_bytes(raw)
    del raw
    check()
    if candidate_id is None:
        model = validate_field_snapshot(payload, node_id=node_id,
                                        execution_fingerprint=execution_fingerprint, check=check)
        if expected_parameters is not None:
            validate_field_ordinary_recipe(payload, expected_parameters)
        evidence = copy.deepcopy(payload["training_evidence"])
        root = {key: copy.deepcopy(payload[key]) for key in (
            "config", "pod_config", "rbf_config", "rbf_shape_parameter", "training_evidence", "fit_report")}
    else:
        # Explicit producer selection, never schema sniffing or a fallback from
        # failed ordinary validation. Only an authenticated order provides ID.
        model = validate_field_candidate_snapshot(payload, node_id=node_id,
            execution_fingerprint=execution_fingerprint, check=check)
        validate_field_candidate_recipe(payload, expected_parameters, candidate_id)
        evidence = inherited_field_evidence(payload)
        root = copy.deepcopy(payload["root_fit"])
    pinned_bytes()
    check()
    guard(path)
    return FieldSnapshotDetails(model, evidence, root, copy.deepcopy(payload["history"]))


def read_field_snapshot(path, *, sha256, node_id, execution_fingerprint, expected_parameters=None, check=lambda: None):
    """Inference-only view of the same authenticated read/validation process."""
    result = read_field_snapshot_details(path, sha256=sha256, node_id=node_id,
        execution_fingerprint=execution_fingerprint, expected_parameters=expected_parameters, check=check)
    return result.model, result.evidence


def validate_field_ordinary_recipe(payload, parameters):
    """Bind validated ordinary evidence to its authenticated producer parameters."""
    if not isinstance(parameters, dict) or "incremental" in parameters or "hpo" in parameters:
        raise ValueError("field parent requires ordinary producer parameters")
    epochs, lr = parameters.get("epochs", 20), parameters.get("lr", .001)
    if (type(epochs) is not int or epochs < 1 or len(payload["history"]) != epochs
            or type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0
            or any(row["lr"] != lr for row in payload["history"])):
        raise ValueError("field parent completed budget or learning rate differs from recipe")
    _validate_structure(payload["config"], payload["training_evidence"], parameters)


def validate_field_candidate_recipe(payload, parameters, candidate_id):
    """Bind inherited artifact to its producer order, budget and frozen recipe."""
    if (not isinstance(parameters, dict) or "incremental" not in parameters or "hpo" in parameters
            or not isinstance(candidate_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id) is None):
        raise ValueError("field candidate requires authenticated producer parameters and order ID")
    validate_incremental(parameters["incremental"], component="FieldSurrogate")
    budget = {key: parameters.get(key, default) for key, default in (
        ("epochs", 4), ("batch_size", 8), ("lr", .001), ("seed", 42))}
    if (any(type(budget[key]) is not int for key in ("epochs", "batch_size", "seed"))
            or type(budget["lr"]) not in (int, float)
            or payload["context"]["budget"] != budget or payload["context"]["candidate_id"] != candidate_id):
        raise ValueError("field candidate completed budget/order differs from recipe")
    _validate_structure(payload["root_fit"]["config"], payload["root_fit"]["training_evidence"], parameters)


def _validate_structure(config, evidence, parameters):
    if (config["hidden_dims"] != parameters.get("hidden_dims", [64, 32])
            or config["dropout"] != parameters.get("dropout", .1)
            or config["seq_len"] != parameters.get("seq_len", 16)
            or evidence["stride"] != parameters.get("stride", 1)
            or config["cond_variables"] != ["condition_" + str(i) for i in range(config["cond_dim"])]
            or config["field_variables"] != ["field_" + str(i) for i in range(config["n_vars"])]):
        raise ValueError("field parent structure or producer axes differ from recipe")
    modes = parameters.get("n_modes")
    threshold = parameters.get("energy_threshold", .99)
    if ((modes is not None and (type(modes) is not int or modes != config["pod_modes"]))
            or type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 < threshold <= 1):
        raise ValueError("field parent POD selection differs from recipe")
    # Full singular values are not in the final snapshot. In near-zero energy
    # cases the producer clamps its denominator and can retain every mode while
    # still reporting energy below threshold. Do not invent a minimum-energy
    # postcondition; the authenticated execution fingerprint pins that setting.
