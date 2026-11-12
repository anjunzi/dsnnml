"""Distinct inherited FieldSurrogate artifact; never claim new POD/RBF fitting."""

import copy
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

import torch

from dsnnml.service.field_snapshot import validate_field_snapshot
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES
from dsnnml.training.field_candidate import (
    FieldCandidateFit,
    field_parent_identity,
    validate_field_candidate_arrays,
)
from dsnnml.training.field_candidate_identity import validate_field_training_evidence
from dsnnml.training.field_inherited_evidence import (
    INHERITED_SCHEMA,
    inherited_field_evidence,
    validate_field_source_evidence,
)
from dsnnml.training.temporal_candidate_resume import cpu_copy

SCHEMA = "field-candidate-final-v1"


def _frozen_identity(model, root_evidence, fit_report):
    digest = hashlib.sha256(json.dumps({"config": vars(model.config), "root_evidence": root_evidence,
        "fit_report": fit_report, "rbf_c": model.rbf.c}, sort_keys=True, allow_nan=False).encode("utf-8"))
    for name, value in sorted(model.named_buffers()):
        digest.update(json.dumps([name, list(value.shape)]).encode("ascii"))
        digest.update(value.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def validate_field_candidate_snapshot(payload, *, node_id, execution_fingerprint, check=lambda: None):
    """Validate owned pinned candidate bytes after restricted decoding.

    Root fit evidence is retained separately from the current training dataset;
    the identity hash checks consistency, not authenticity of untrusted uploads.
    """
    keys = {"schema", "node_id", "execution_fingerprint", "context", "root_fit", "state_dict",
            "history", "best_epoch", "candidate_rows", "frozen_identity", "normalization_policy"}
    if (not isinstance(payload, dict) or set(payload) != keys or payload["schema"] != SCHEMA
            or payload["node_id"] != node_id or payload["execution_fingerprint"] != execution_fingerprint
            or payload["normalization_policy"] != "frozen_parent_pod_rbf_and_normalization"):
        raise ValueError("invalid field candidate artifact identity")
    root = payload["root_fit"]
    if not isinstance(root, dict) or set(root) != {"config", "pod_config", "rbf_config", "rbf_shape_parameter", "fit_report", "training_evidence"}:
        raise ValueError("invalid field candidate root fit descriptor")
    context = payload["context"]
    if (not isinstance(context, dict) or set(context) != {"candidate_id", "parent_identity", "dataset_fingerprint", "device", "budget"}
            or not isinstance(context["candidate_id"], str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", context["candidate_id"]) is None
            or not isinstance(context["parent_identity"], str) or re.fullmatch("[0-9a-f]{64}", context["parent_identity"]) is None
            or context["device"] != "cpu"):
        raise ValueError("invalid field candidate lineage")
    budget = context["budget"]
    if (not isinstance(budget, dict) or set(budget) != {"epochs", "batch_size", "lr", "seed"}
            or type(budget["epochs"]) is not int or not 1 <= budget["epochs"] <= 256
            or type(budget["batch_size"]) is not int or not 1 <= budget["batch_size"] <= 1024
            or type(budget["seed"]) is not int or not 0 <= budget["seed"] < 2**32
            or type(budget["lr"]) not in (int, float) or not 0 < budget["lr"] <= 1
            or not isinstance(payload["history"], list) or len(payload["history"]) != budget["epochs"]):
        raise ValueError("invalid field candidate completed budget")
    history = payload["history"]
    if any(not isinstance(row, dict) or set(row) != {"epoch", "train_loss", "val_loss"} for row in history):
        raise ValueError("invalid field candidate history")
    # Reuse numerical validation against the original fit provenance. This view
    # is not persisted or exposed as an ordinary newly-fitted training artifact.
    view = {**copy.deepcopy(root), "schema_version": "2.0", "kind": "inference_snapshot", "component": "FieldSurrogate",
            "node_id": node_id, "execution_fingerprint": execution_fingerprint, "state_dict": payload["state_dict"],
            "history": [{**row, "lr": float(budget["lr"])} for row in history], "best_epoch": payload["best_epoch"]}
    model = validate_field_snapshot(view, node_id=node_id, execution_fingerprint=execution_fingerprint, check=check)
    evidence = inherited_field_evidence(payload)
    validate_field_source_evidence(evidence, vars(model.config))
    if (evidence["dataset_fingerprint"]["spatial_sha256"] != root["training_evidence"]["dataset_fingerprint"]["spatial_sha256"]
            or payload["frozen_identity"] != _frozen_identity(model, root["training_evidence"], root["fit_report"])):
        raise ValueError("field candidate frozen spatial/normalization identity mismatch")
    return model


def save_field_candidate_snapshot(path, result, parent, parent_evidence, fit_report, arrays, *, node_id,
                                  execution_fingerprint, root_fit=None, check=lambda: None):
    """Save inherited weights with one authenticated, generation-invariant root.

    Ordinary parents supply their fit record; inherited parents must also supply
    their validated original root descriptor. Never reconstruct it from current
    data or embed a recursive chain. Public admission remains a separate gate.
    """
    if not isinstance(result, FieldCandidateFit):
        raise ValueError("field candidate artifact requires a candidate result")
    identity = validate_field_candidate_arrays(parent, parent_evidence, arrays, result.context["budget"]["batch_size"],
                                               check=lambda point: check())
    if (result.parent_identity != field_parent_identity(parent, parent_evidence) or result.dataset_fingerprint != identity
            or result.context["dataset_fingerprint"] != identity or result.context["parent_identity"] != result.parent_identity
            or vars(result.model.config) != vars(parent.config)):
        raise ValueError("field candidate result differs from authenticated parent/data")
    expected_root = {"config": copy.deepcopy(vars(parent.config)), "pod_config": copy.deepcopy(vars(parent.pod.config)),
            "rbf_config": copy.deepcopy(vars(parent.rbf.config)), "rbf_shape_parameter": float(parent.rbf.c),
            "fit_report": copy.deepcopy(fit_report), "training_evidence": copy.deepcopy(parent_evidence)}
    if parent_evidence["schema"] == INHERITED_SCHEMA:
        if not isinstance(root_fit, dict) or set(root_fit) != set(expected_root):
            raise ValueError("inherited field parent requires its original root fit")
        root = copy.deepcopy(root_fit)
        if any(root[key] != expected_root[key] for key in set(root) - {"training_evidence"}):
            raise ValueError("inherited field root differs from authenticated parent")
        validate_field_training_evidence(root["training_evidence"], vars(parent.config), stride=parent_evidence["stride"])
    else:
        root = expected_root
        if root_fit is not None and root_fit != root:
            raise ValueError("ordinary field root differs from authenticated parent")
    frozen = _frozen_identity(parent, root["training_evidence"], root["fit_report"])
    if (parent_evidence["schema"] == INHERITED_SCHEMA and parent_evidence["frozen_fit_identity"] != frozen
            or _frozen_identity(result.model, root["training_evidence"], root["fit_report"]) != frozen):
        raise ValueError("field candidate result changed frozen state or root provenance")
    payload = {"schema": SCHEMA, "node_id": node_id, "execution_fingerprint": execution_fingerprint,
               "context": copy.deepcopy(result.context), "root_fit": root, "state_dict": cpu_copy(result.model.state_dict()),
               "history": copy.deepcopy(result.history), "best_epoch": result.best_epoch, "candidate_rows": len(arrays["conditions"]),
               "frozen_identity": frozen, "normalization_policy": result.normalization_policy}
    validate_field_candidate_snapshot(payload, node_id=node_id, execution_fingerprint=execution_fingerprint, check=check)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        torch.save(payload, temporary)
        if temporary.stat().st_size > MAX_SNAPSHOT_BYTES:
            raise ValueError("field candidate snapshot byte budget exceeded")
        check()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
