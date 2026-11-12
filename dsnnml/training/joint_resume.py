"""Pure owned joint epoch structure and fitted-projection recovery."""

import hashlib
import json

import torch

from dsnnml.training.temporal_candidate_resume import _same, _tensor, cpu_copy
from dsnnml.training.temporal_field_training import temporal_source_identity


def recovery_context(data, parameters, training_id):
    return {"training_id": training_id, "source_identity": temporal_source_identity(data),
            "parameters": dict(parameters), "device": "cpu", "budget": {
                name: parameters.get(name, default) for name, default in (
                    ("epochs", 4), ("batch_size", 8), ("lr", .001), ("seed", 42))}}


def projection_payload(projection, context):
    from dsnnml.training.temporal_field_artifact import _PROJECTION_SCHEMA

    return {"schema": _PROJECTION_SCHEMA, "node_id": "joint",
        "execution_fingerprint": hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        "source_identity": projection.source_identity, "basis_identity": projection.basis_identity,
        "n_modes": projection.pod.config.n_modes, "report": cpu_copy(projection.report),
        "state_dict": cpu_copy(projection.pod.state_dict())}


def restore_projection(resume, context, data, *, batch_interval=0):
    from dsnnml.training.temporal_field_artifact import _PROJECTION_SCHEMA, _restore_projection

    if (not isinstance(resume, dict) or set(resume) != {"schema", "context", "projection", "initial_state", "progress"}
            or resume["schema"] != ("joint-temporal-batch-v1" if batch_interval else "joint-temporal-epoch-v1")
            or not _same(resume["context"], context)):
        raise ValueError("joint epoch identity/configuration mismatch")
    payload = resume["projection"]
    if not isinstance(payload, dict) or set(payload) != {
            "schema", "node_id", "execution_fingerprint", "source_identity", "basis_identity", "n_modes", "report", "state_dict"}:
        raise ValueError("invalid joint projection state")
    if not isinstance(payload["state_dict"], dict) or any(
            not isinstance(v, torch.Tensor) or v.device.type != "cpu" or v.layout != torch.strided
            for v in payload["state_dict"].values()):
        raise ValueError("joint projection requires dense CPU tensors")
    expected = hashlib.sha256(json.dumps(context, sort_keys=True, allow_nan=False).encode()).hexdigest()
    if payload["schema"] != _PROJECTION_SCHEMA:
        raise ValueError("invalid joint projection schema")
    result = _restore_projection(payload, data, node_id="joint", execution_fingerprint=expected)
    modes = context["parameters"].get("n_modes")
    if modes is not None and result.pod.config.n_modes != modes:
        raise ValueError("joint projection rank differs from configuration")
    return result


def validate_initial(saved, initial):
    if not isinstance(saved, dict) or set(saved) != set(initial):
        raise ValueError("invalid joint initialization reference")
    for name, expected in initial.items():
        if not _tensor(saved[name], expected) or not torch.equal(saved[name], expected):
            raise ValueError("joint initialization reference differs from original seeded model")
