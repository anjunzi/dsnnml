"""Load only a pinned service-owned CNN snapshot; never modify its parent Run."""

import re

from dsnnml.domain.incremental import validate_incremental
from dsnnml.service.parent_snapshot import read_pinned_snapshot


def validate_parent_snapshot(payload, parameters, expected, dataset_sha256):
    """Validate a decoded snapshot without changing tensors, a model, or RNG state.

    ``payload`` must contain CPU tensors; ``expected`` is the candidate state_dict.
    Deserialization and resource
    isolation remain the caller's responsibility; this is not a public preflight.
    Returned normalization tensors are borrowed and must be treated as read-only.
    """
    import torch

    if (not isinstance(payload, dict) or payload.get("schema_version") != "1.0"
            or payload.get("kind") != "inference_snapshot"
            or payload.get("component") != "CNNFieldEncoder"):
        raise ValueError("incremental parent is not a CNN inference snapshot")
    parent_digest = payload.get("dataset_sha256")
    if not isinstance(parent_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", parent_digest):
        raise ValueError("invalid incremental parent dataset checksum")
    if parent_digest == dataset_sha256:
        raise ValueError("incremental candidates require a new dataset artifact")
    parent_parameters = payload.get("parameters")
    if not isinstance(parent_parameters, dict):
        raise ValueError("invalid incremental parent parameters")
    for name in ("input_variables", "output_variables", "grid_length", "grid_depth", "grid_height", "grid_width", "channels", "kernel_size", "component_definition"):
        if parent_parameters.get(name) != parameters.get(name):
            raise ValueError("incremental architecture or physical axis mismatch: " + name)
    state = payload.get("state_dict")
    if not isinstance(state, dict) or set(state) != set(expected):
        raise ValueError("invalid incremental parent tensor state")
    for name, value in state.items():
        reference = expected[name]
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                or value.dtype != reference.dtype or value.shape != reference.shape
                or not torch.isfinite(value).all()):
            raise ValueError("invalid incremental parent tensor state")
        if name.endswith("running_var") and (value < 0).any():
            raise ValueError("invalid parent normalization variance")
        if name.endswith("num_batches_tracked") and (value < 0).any():
            raise ValueError("invalid parent batch counter")
    values = []
    dimensions = {"input_mean": len(parameters["input_variables"]), "input_scale": len(parameters["input_variables"]),
                  "output_mean": len(parameters["output_variables"]), "output_scale": len(parameters["output_variables"])}
    for name, width in dimensions.items():
        value = payload.get(name)
        if (not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.layout != torch.strided
                or value.dtype != torch.float32 or value.shape != (width,)
                or not torch.isfinite(value).all() or (name.endswith("scale") and not (value > 0).all())):
            raise ValueError("invalid inherited normalization: " + name)
        values.append(value)
    return tuple(values)


def load_parent(context, parameters, model, dataset_sha256):
    import torch

    spec = parameters["incremental"]
    validate_incremental(spec)
    root = context.runtime.local_workspace()
    parent = root.parent / spec["parent_job_id"]
    if parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("incremental parent must be a different service-owned Run")
    payload = read_pinned_snapshot(parent, spec, "CNNFieldEncoder")
    transfer_report = None
    source_for_target = None
    if "transfer" in spec:
        from dsnnml.service.cnn_transfer import prepare_cnn_transfer, verify_cnn_transfer_parent

        verify_cnn_transfer_parent(parent, spec, payload)
        values, transfer_report, source_for_target = prepare_cnn_transfer(payload, parameters, model, dataset_sha256)
    else:
        values = validate_parent_snapshot(payload, parameters, model.state_dict(), dataset_sha256)
    from dsnnml.training.cnn_update import cnn_update_plan

    plan = cnn_update_plan(model, parameters)
    reset_counters = None if plan is None else set(plan["updated_buffer_names"])
    inherited_state = payload["state_dict"]
    if source_for_target is not None:
        inherited_state = dict(model.state_dict())
        for target, source in source_for_target.items():
            inherited_state[target] = payload["state_dict"][source]
    # Install only after every check; do not mutate tensors owned by the snapshot.
    state = {name: torch.zeros_like(value) if name.endswith("num_batches_tracked")
             and (reset_counters is None or name in reset_counters) else value
             for name, value in inherited_state.items()}
    model.load_state_dict(state)
    lineage = {**spec, "status": "candidate_pending_approval", "auto_publish": False,
        "parent_dataset_sha256": payload["dataset_sha256"], "candidate_dataset_sha256": dataset_sha256,
        "normalization": "frozen_parent_training_statistics", "optimizer": "new_Adam",
        "catastrophic_forgetting_evaluated": False}
    if plan is not None:
        lineage["update_plan"] = plan
    if transfer_report is not None:
        lineage["transfer_plan"] = transfer_report
    return values, lineage
