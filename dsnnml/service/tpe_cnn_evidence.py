"""Internal CPU CNN completion evidence; no client-supplied scores or training.

Only service-owned candidates are supported. Byte pins detect accidental changes,
not a hostile writer with access to the journal, dataset and checkpoints.
"""

import hashlib
import json
import zipfile
from pathlib import Path

from dsnnml._paths import io_path
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot, validate_trial_record


def candidate_fingerprint(identity, event, parameters):
    """Bind the full prepared parameters to the committed suggestion and search."""
    value = {"contract": "tpe-cnn-candidate-v1", "search": identity,
             "suggestion": {key: event[key] for key in ("identity", "number", "params")},
             "parameters": parameters}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def completion_observation(spec, record):
    """Map validated server completion fields, not client scores, into an observation."""
    from dsnnml.training.tpe_replay import _validate, _validate_objective_vector

    # Legacy callers already validate their scalar receipt. Preserve that path's
    # work rather than repeating architecture checks throughout ancestor reads.
    if spec is None or (isinstance(spec, dict) and spec.get("version") in {
            "finite-tpe-replay-v1", "finite-tpe-architecture-replay-v1"}):
        return record["best_val_loss"]
    _validate(spec, [])
    validate_trial_record(record, record["trial"], record["parameters"], require_parameter_count=True)
    if spec is not None and spec["version"] == "finite-tpe-multi-objective-replay-v1":
        values = {"validation_standardized_mse": record["best_val_loss"],
                  "trainable_parameter_count": record["trainable_parameter_count"]}
        vector = [values[name] for name in spec["multi_objective"]["objectives"]]
        _validate_objective_vector(spec, vector)
        return vector
    return record["best_val_loss"]


def validate_receipt(identity, event, receipt, *, spec=None):
    """Validate immutable receipt relationships, not revalidate files or tensors."""
    if not isinstance(receipt, dict) or set(receipt) != {"record", "checkpoint", "fingerprint"}:
        raise ValueError("invalid TPE completion receipt")
    record = receipt["record"]
    if not isinstance(record, dict) or set(record) != {
            "trial", "parameters", "best_epoch", "best_val_loss", "trainable_parameter_count"}:
        raise ValueError("invalid TPE completion record")
    parameters = record["parameters"]
    if not isinstance(parameters, dict) or any(
            key not in parameters or type(parameters[key]) is not type(value) or parameters[key] != value
            for key, value in event["params"].items()):
        raise ValueError("CNN parameters differ from TPE suggestion")
    validate_trial_record(record, event["number"] + 1, parameters, require_parameter_count=True)
    fingerprint = candidate_fingerprint(identity, event, parameters)
    pointer = receipt["checkpoint"]
    if (receipt["fingerprint"] != fingerprint or not isinstance(pointer, dict)
            or not isinstance(pointer.get("manifest"), dict)
            or pointer["manifest"].get("execution_fingerprint") != fingerprint):
        raise ValueError("TPE checkpoint candidate fingerprint mismatch")
    if event["kind"] == "completed" and event["value"] != completion_observation(spec, record):
        raise ValueError("TPE observation differs from completion receipt")


def cnn_candidate(identity, event, context, attempt):
    """Validate the trusted prepared context before reserving or observing it."""
    from dsnnml.service.cnn_execution import _parameters

    if event["kind"] != "pending":
        raise ValueError("TPE completion requires a pending suggestion")
    if (context.component != "CNNFieldEncoder" or context.runtime is None
            or context.runtime.device != "cpu"
            or set(context.runtime.metadata) - {"defer_cnn_checkpoint_cleanup"}
            or {"hpo", "incremental"}.intersection(context.parameters)):
        raise ValueError("unsupported TPE completion context")
    parameters = _parameters(context)
    for key, value in event["params"].items():
        if key not in parameters or type(parameters[key]) is not type(value) or parameters[key] != value:
            raise ValueError("CNN parameters differ from TPE suggestion")
    fingerprint = candidate_fingerprint(identity, event, parameters)
    if context.execution_fingerprint != fingerprint:
        raise ValueError("TPE context candidate fingerprint mismatch")
    number = event["number"] + 1
    root = Path(attempt).absolute() / f"trial-{number:03d}"
    if context.runtime.local_workspace().absolute() != root or root.resolve() != root:
        raise ValueError("TPE completion requires its owned candidate directory")
    return {"number": event["number"], "parameters": parameters, "fingerprint": fingerprint}


def _checkpoint(identity, event, context, attempt, *, completed, expected=None):
    candidate = cnn_candidate(identity, event, context, attempt)
    parameters, fingerprint = candidate["parameters"], candidate["fingerprint"]
    number = event["number"] + 1
    token = context.cancellation_token
    pointer = checkpoint_snapshot(attempt, number, context.component, context.node_id,
                                  parameters["epochs"], cancellation_token=token,
                                  require_completed=completed, expected=expected)
    if pointer["manifest"]["execution_fingerprint"] != fingerprint:
        raise ValueError("TPE checkpoint candidate fingerprint mismatch")
    checkpoint = (Path(attempt) / pointer["path"]).parent / pointer["manifest"]["checkpoint_file"]
    with zipfile.ZipFile(io_path(checkpoint)) as archive:
        entries = archive.infolist()
        if len(entries) > 4096 or sum(entry.file_size for entry in entries) > 1024 * 1024 * 1024:
            raise ValueError("TPE checkpoint archive exceeds expanded bounds")
    return candidate, pointer


def cnn_progress(identity, event, context, attempt, *, expected=None):
    """Validate pinned partial/full CNN tensors without training or saving them."""
    from dsnnml.service.tpe_delivery_audit import reuse_numerical_observation

    def snapshot():
        from dsnnml.service.cnn_search_resume import search_identity

        candidate, pointer = _checkpoint(identity, event, context, attempt, completed=False, expected=expected)
        # search_identity rehashes the dataset and implementation, not only the
        # artifact's declared checksum. Bind the whole transport context too:
        # metadata, extra inputs and runtime routing must never borrow a proof.
        value = {"identity": identity, "event": event, "candidate": candidate, "checkpoint": pointer,
                 "search": search_identity(context), "component": context.component,
                 "node_id": context.node_id, "stage_id": context.stage_id,
                 "fingerprint": context.execution_fingerprint, "request_id": context.request_id,
                 "payload": context.payload,
                 "inputs": {name: artifact.to_dict() for name, artifact in context.inputs.items()},
                 "envelope": context.envelope.to_dict() if context.envelope is not None else None,
                 "runtime": context.runtime.to_dict()}
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")

    key = (str(Path(attempt).absolute()), context.node_id, context.stage_id)
    return reuse_numerical_observation(key,
        lambda: _cnn_progress(identity, event, context, attempt, expected=expected), snapshot,
        cancellation_token=context.cancellation_token)


def _cnn_progress(identity, event, context, attempt, *, expected=None):
    """Complete numerical validator, including its original checkpoint recheck."""
    from dsnnml.service.cnn_execution import execute_cnn_field

    candidate, pointer = _checkpoint(identity, event, context, attempt, completed=False, expected=expected)
    manifest = pointer["manifest"]
    progress = (manifest["completed_epoch"], manifest.get("completed_batches", 0))
    result = execute_cnn_field(context, _inspect_progress=progress)
    checkpoint_snapshot(attempt, event["number"] + 1, context.component, context.node_id,
        candidate["parameters"]["epochs"], expected=pointer, cancellation_token=context.cancellation_token,
        require_completed=False)
    return {"candidate": candidate, "checkpoint": pointer, "progress": result.outputs}


def cnn_completion(identity, event, context, attempt):
    """Reopen a final checkpoint through the real CNN validator, never fit/export.

    The caller supplies a trusted context with the bound candidate fingerprint.
    Temporal, incremental, HPO and GPU routes remain rejected because they can
    dispatch before the completed-only guard is reached.
    """
    from dsnnml.service.cnn_execution import execute_cnn_field

    candidate, pointer = _checkpoint(identity, event, context, attempt, completed=True)
    parameters, fingerprint = candidate["parameters"], candidate["fingerprint"]
    number, token = event["number"] + 1, context.cancellation_token
    result = execute_cnn_field(context, _selection_only=True, _require_completed=True)
    checkpoint_snapshot(attempt, number, context.component, context.node_id, parameters["epochs"],
                        expected=pointer, cancellation_token=token)
    receipt = {"record": {"trial": number, "parameters": parameters, **result.outputs},
               "checkpoint": pointer, "fingerprint": fingerprint}
    validate_receipt(identity, event, receipt)
    return receipt
