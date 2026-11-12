"""Transformer search identity and byte evidence, not Run authorization."""

import hashlib
import json
import math
import re
import sys
from importlib.metadata import version
from pathlib import Path

from dsnnml.service.anomaly_search_plan import anomaly_parameter_count
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot

_MODULES = (
    "domain/anomaly_parameters.py", "domain/anomaly_search.py",
    "domain/execution.py",
    "service/anomaly_search_admission.py",
    "service/anomaly_search_lifecycle.py",
    "service/anomaly_search_dispatch.py",
    "service/anomaly_preview_budget.py", "service/order_repository.py",
    "service/anomaly_search_isolated_preview.py",
    "service/anomaly_search_supervision.py", "service/node_worker.py",
    "service/anomaly_search_authority.py", "service/stage_manifest.py", "domain/initialization.py",
    "service/search_run_authority.py",
    "service/anomaly_search_import.py",
    "service/anomaly_search_preview.py",
    "service/anomaly_search_execution.py", "service/anomaly_search_plan.py",
    "service/anomaly_search_evidence.py", "service/anomaly_execution.py", "service/anomaly_snapshot.py",
    "service/anomaly_search_recovery_plan.py", "service/anomaly_search_numerical.py", "training/cnn_batch_progress.py",
    "service/cnn_search_evidence.py", "service/checkpoint_integrity.py", "service/cnn_execution.py", "_paths.py",
    "training/anomaly_data.py", "training/anomaly_metrics.py", "training/hpo.py",
    "training/resume_checkpoint.py", "domain/transformer_architecture.py", "models/transformer_anomaly.py",
)


def search_identity(context, dataset_sha256, candidates):
    if type(dataset_sha256) is not str or re.fullmatch("[0-9a-f]{64}", dataset_sha256) is None:
        raise ValueError("invalid Transformer search dataset digest")
    root = Path(__file__).resolve().parent.parent
    value = {"contract": "transformer-search-v1", "component": context.component, "node_id": context.node_id,
             "execution_fingerprint": context.execution_fingerprint, "parameters": context.parameters,
             "candidates": candidates, "dataset_sha256": dataset_sha256, "device": context.runtime.device,
             "objective": "final_epoch_validation_standardized_mse",
             "python": list(sys.version_info[:3]),
             "packages": {name: version(name) for name in ("torch", "numpy", "onnx", "onnxruntime")},
             "implementation": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in _MODULES}}
    # Own all nested values and normalize them to the actual JSON contract.
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return {"sha256": hashlib.sha256(encoded).hexdigest(), "value": json.loads(encoded)}


def validate_trial_record(record, number, parameters):
    if (not isinstance(record, dict) or set(record) != {"trial", "parameters", "validation_standardized_mse",
            "completed_epoch", "validation_samples", "trainable_parameter_count", "checkpoint"}
            or type(record["trial"]) is not int or record["trial"] != number
            or record["parameters"] != parameters
            or type(record["completed_epoch"]) is not int or record["completed_epoch"] != parameters["epochs"]):
        raise ValueError("Transformer candidate record identity or progress differs")
    loss = record["validation_standardized_mse"]
    if type(loss) not in (int, float) or not 0 <= loss <= sys.float_info.max or not math.isfinite(loss):
        raise ValueError("Transformer validation evidence is invalid")
    if type(record["validation_samples"]) is not int or record["validation_samples"] < 2:
        raise ValueError("Transformer validation sample evidence is invalid")
    count = record["trainable_parameter_count"]
    if type(count) is not int or count != anomaly_parameter_count(parameters):
        raise ValueError("Transformer parameter count differs from architecture")
    snapshot = record["checkpoint"]
    if (not isinstance(snapshot, dict) or set(snapshot) != {"path", "sha256", "size_bytes", "manifest",
            "checkpoint_bytes_revalidated"} or snapshot["checkpoint_bytes_revalidated"] is not True):
        raise ValueError("Transformer candidate checkpoint evidence is invalid")


def trial_fingerprint(parent, dataset_sha256, number, parameters):
    return hashlib.sha256(json.dumps({"contract": "transformer-search-v1", "parent": parent,
        "trial": number, "parameters": parameters, "dataset_sha256": dataset_sha256},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def trial_checkpoint(root, number, context, parameters, *, expected=None, token=None, require_completed=True):
    snapshot = checkpoint_snapshot(root, number, context.component, context.node_id, parameters["epochs"],
                                   expected=expected, cancellation_token=token, require_completed=require_completed)
    if snapshot["manifest"]["execution_fingerprint"] != context.execution_fingerprint:
        raise ValueError("Transformer checkpoint execution identity differs")
    return snapshot
