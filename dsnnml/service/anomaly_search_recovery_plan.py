"""Read-only first-attempt recovery planning; not authorization or execution.

The caller independently establishes the failed source Run and charged elapsed
time. Plans remain conditional on pinned-data and numerical-state validation.
"""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

from dsnnml.service.anomaly_search_evidence import trial_fingerprint, validate_trial_record
from dsnnml.service.cnn_search_evidence import _regular_file, checkpoint_snapshot
from dsnnml.training.anomaly_data import _check_model_binding, open_anomaly_search_dataset
from dsnnml.training.hpo import _budget_check

MAX_PROGRESS_BYTES = 1024 * 1024


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate Transformer progress field")
        result[key] = value
    return result


def _number(value):
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max and math.isfinite(value)


def _dataset_digest(path, check):
    path = _regular_file(path)
    size = path.stat().st_size
    digest = hashlib.sha256()
    observed = 0
    with path.open("rb") as stream:
        while True:
            check()
            chunk = stream.read(min(1024 * 1024, size - observed + 1))
            if not chunk:
                break
            observed += len(chunk)
            if observed > size:
                raise ValueError("Transformer recovery dataset grew during verification")
            digest.update(chunk)
    if observed != size:
        raise ValueError("Transformer recovery dataset size changed")
    return digest.hexdigest()


def _validate_dataset(root, expected, records, check):
    """Read-only source validation, temporary maps are owned by the loader.

    This checks numeric structure, not semantic independence or model metrics.
    Execution must pin/revalidate its own input before using a recovery plan.
    """
    path = root / "dataset.npz"
    if _dataset_digest(path, check) != expected["dataset_sha256"]:
        raise ValueError("Transformer recovery dataset digest differs")
    with open_anomaly_search_dataset(path, cancellation_check=check) as dataset:
        for parameters in expected["candidates"]:
            check()
            _check_model_binding(parameters, dataset.seq_len, dataset.n_sensors)
        count = len(dataset.validation_windows)
        if any(record["validation_samples"] != count for record in records):
            raise ValueError("Transformer recovery validation sample count differs")
    if _dataset_digest(path, check) != expected["dataset_sha256"]:
        raise ValueError("Transformer recovery dataset changed during validation")
    return count


def read_recovery_plan(path, expected_identity, *, source_run_id, source_status, charged_elapsed_seconds,
                       cancellation_token=None):
    if source_status != "failed" or not source_run_id:
        raise ValueError("Transformer recovery requires independently verified failed source Run")
    source = _regular_file(Path(path))
    with source.open("rb") as stream:
        raw = stream.read(MAX_PROGRESS_BYTES + 1)
    if not 0 < len(raw) <= MAX_PROGRESS_BYTES:
        raise ValueError("Transformer progress exceeds byte bound")
    try:
        state = json.loads(raw, object_pairs_hook=_pairs)
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid Transformer progress JSON") from error
    required = {"schema_version", "run_id", "node_id", "phase", "trials", "reserved_epochs", "selected_trial",
                "resume_supported", "timeout_seconds", "elapsed_seconds", "dataset_sha256", "search_identity",
                "active_trial", "interrupted_phase", "error_type"}
    expected = expected_identity["value"]
    if (not isinstance(state, dict) or set(state) != required or state["schema_version"] != "1.1"
            or state["run_id"] != source_run_id or state["node_id"] != expected["node_id"]
            or state["phase"] != "failed" or state["resume_supported"] is not False
            or state["dataset_sha256"] != expected["dataset_sha256"]
            or json.dumps(state["search_identity"], sort_keys=True, allow_nan=False)
               != json.dumps(expected_identity, sort_keys=True, allow_nan=False)
            or not isinstance(state["error_type"], str) or not 0 < len(state["error_type"]) <= 128):
        raise ValueError("Transformer source progress identity differs")
    seconds = state["timeout_seconds"]
    if (not _number(seconds) or seconds != expected["parameters"]["hpo"]["timeout_seconds"]
            or not _number(state["elapsed_seconds"]) or not _number(charged_elapsed_seconds)
            or charged_elapsed_seconds < state["elapsed_seconds"]):
        raise ValueError("Transformer recovery cannot reset or undercharge elapsed budget")
    if charged_elapsed_seconds >= seconds:
        raise TimeoutError("Transformer search budget exhausted")
    verification_started = time.monotonic()
    check = _budget_check(seconds - charged_elapsed_seconds, cancellation_token)
    candidates = expected["candidates"]
    records = state["trials"]
    active = state["active_trial"]
    if (not isinstance(records, list) or len(records) > len(candidates)
            or type(active) is not int or not len(records) <= active <= min(len(records) + 1, len(candidates))
            or type(state["reserved_epochs"]) is not int
            or state["reserved_epochs"] != sum(p["epochs"] for p in candidates[:active])):
        raise ValueError("Transformer source reservation or candidate progress differs")
    phase = state["interrupted_phase"]
    if phase == "preparing":
        valid_phase = active == 0 and not records and state["selected_trial"] is None
    elif phase == "training_candidate":
        valid_phase = active == len(records) + 1 and state["selected_trial"] is None
    elif phase == "candidate_completed":
        valid_phase = active == len(records) > 0 and state["selected_trial"] is None
    elif phase in {"delivering", "publishing"}:
        valid_phase = active == len(records) == len(candidates) and type(state["selected_trial"]) is int
    else:
        valid_phase = False
    if not valid_phase:
        raise ValueError("Transformer source failure phase is inconsistent")
    for number, record in enumerate(records, 1):
        parameters = candidates[number - 1]
        validate_trial_record(record, number, parameters)
        snapshot = checkpoint_snapshot(source.parent, number, expected["component"], expected["node_id"],
            parameters["epochs"], expected=record["checkpoint"], cancellation_token=cancellation_token)
        if snapshot["manifest"]["execution_fingerprint"] != trial_fingerprint(
                expected["execution_fingerprint"], expected["dataset_sha256"], number, parameters):
            raise ValueError("Transformer source candidate execution fingerprint differs")
    if phase in {"delivering", "publishing"}:
        selected = min(range(len(records)), key=lambda i: records[i]["validation_standardized_mse"]) + 1
        if state["selected_trial"] != selected:
            raise ValueError("Transformer source selected candidate differs from validation evidence")
    validation_samples = _validate_dataset(source.parent, expected, records, check)
    check()
    verification_seconds = time.monotonic() - verification_started
    remaining = seconds - charged_elapsed_seconds - verification_seconds
    if remaining <= 0:
        raise TimeoutError("Transformer search budget exhausted during verification")
    return {"source_run_id": source_run_id, "remaining_seconds": remaining,
            "verification_seconds": verification_seconds,
            "charged_elapsed_seconds": charged_elapsed_seconds, "prior_reserved_epochs": state["reserved_epochs"],
            "actions": [{"trial": number, "action": "verify_completed" if number <= len(records)
                         else "inspect_active" if number == active else "start"}
                        for number in range(1, len(candidates) + 1)],
            "dataset_revalidated": True, "validation_samples": validation_samples,
            "requires_dataset_revalidation": True, "requires_numerical_validation": True}
