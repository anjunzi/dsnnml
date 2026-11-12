"""Materialize an internal delivery for a future Run runner, without admission.

Caller owns/serializes the workspace and first revalidates source/data and the
completed training checkpoint. No training, model loading, job status changes or
checkpoint cleanup here. Only the final receipt constitutes a registered set.
The immutable base card is separate from the runner's mutable root card.json.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from dsnnml.service.cnn_temporal_delivery import (
    FILES,
    MANIFEST,
    _read,
    inspect_cnn_temporal_delivery,
)

RECEIPT = "cnn_temporal_publication.json"
DESTINATIONS = {"model.onnx": "onnx/blackbox_step.onnx",
                "model.pt": "cnn_temporal/model.pt",
                "report.json": "cnn_temporal/report.json",
                "card.json": "cnn_temporal/delivery_card.json"}
BASE_CARD = "cnn_temporal/base_card.json"


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")


def _evidence(raw):
    return {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}


def _check_existing(path, raw):
    if path.exists() or path.is_symlink():
        if _read(path, len(raw)) != raw:
            raise ValueError("CNN temporal publication conflicts with existing file: " + path.name)
        return True
    return False


def _install(path, raw):
    if _check_existing(path, raw):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.resolve() != path.parent.absolute():
        raise ValueError("redirected CNN temporal publication directory")
    # Copy into a fresh inode, then link exclusively. Never alias source files.
    fd, temporary = tempfile.mkstemp(prefix=".cnn-publication-", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink()


def publish_cnn_temporal_delivery(workspace, *, expected_model_identity, cancellation_token=None):
    """Register fixed paths idempotently; incomplete copies remain retryable.

    A preexisting receipt must match exactly, and all its files must still
    exist/match: committed corruption is never silently repaired. Uncommitted
    identical files can be reused after I/O failure/cancellation. This does not
    expose HTTP downloads or write the public mutable card.
    """
    workspace = Path(workspace).absolute()
    if workspace.resolve() != workspace or not workspace.is_dir():
        raise ValueError("publication requires an existing unredirected Run workspace")

    def check(point):
        if cancellation_token is not None:
            cancellation_token.raise_if_requested(point)

    check("cnn_temporal_publication_start")
    paths = inspect_cnn_temporal_delivery(workspace, expected_model_identity=expected_model_identity)
    manifest = json.loads(_read(workspace / MANIFEST, 64 * 1024))
    payloads = {}
    for name, limit in FILES.items():
        raw = _read(paths[name], limit)
        if _evidence(raw) != manifest["files"][name]:
            raise ValueError("CNN temporal source changed during publication")
        payloads[DESTINATIONS[name]] = raw
    card = json.loads(payloads[DESTINATIONS["card.json"]])
    report = json.loads(payloads[DESTINATIONS["report.json"]])
    if (card["model_identity"] != expected_model_identity or report["model_identity"] != expected_model_identity
            or card["evaluation"] != report["evaluation"] or card["training"] != report["training"]
            or card["production_ready"] is not False or card["release_approved"] is not False):
        raise ValueError("inconsistent CNN temporal delivery metadata")
    # These fields must come from the selected real model, never guessed defaults.
    if (type(card["num_params"]) is not int or card["num_params"] < 1
            or type(card["trainable_params"]) is not int
            or not 0 < card["trainable_params"] <= card["num_params"]):
        raise ValueError("invalid CNN temporal parameter counts")
    artifacts = {"onnx_step_model": str(workspace / DESTINATIONS["model.onnx"]),
                 "checkpoint": str(workspace / DESTINATIONS["model.pt"]),
                 "report": str(workspace / DESTINATIONS["report.json"]),
                 "event_log": str(workspace / "events.jsonl")}
    base = {"schema_version": "1.0", "generated_at": card["generated_at"],
            "job_id": workspace.name, "subject_id": workspace.name,
            "subject_name": "Frozen CNN to LSTM physical next-step regression",
            "architecture": card["architecture"], "framework": card["framework"],
            "num_params": card["num_params"],
            "input_variables": card["input"]["parameters"]["input_variables"],
            "output_variables": card["output"]["variables"],
            "normalization": card["normalization"], "training": card["training"],
            "evaluation": card["evaluation"], "physics": {"enabled": False}, "artifacts": artifacts,
            "extra": {key: card[key] for key in (
                "model_identity", "source_identity", "dataset_identity", "trainable_params",
                "input", "output", "prediction_horizon_steps", "dynamic_axes", "limitations", "training_parameters",
                "production_ready", "release_approved")}}
    payloads[BASE_CARD] = _encode(base)
    receipt = _encode({"contract": "cnn-temporal-publication-v1", "run_id": workspace.name,
                      "model_identity": expected_model_identity,
                      "files": {name: _evidence(raw) for name, raw in payloads.items()}})
    committed = _check_existing(workspace / RECEIPT, receipt)
    # Preflight every path before any writes. Do not overwrite unrelated output.
    for name, raw in payloads.items():
        path = workspace / name
        if path.resolve() != path.absolute():
            raise ValueError("redirected CNN temporal publication path")
        exists = _check_existing(path, raw)
        if committed and not exists:
            raise ValueError("committed CNN temporal publication file missing")
    for name, raw in payloads.items():
        check("cnn_temporal_publication_file")
        _install(workspace / name, raw)
    check("cnn_temporal_before_publication_commit")
    _install(workspace / RECEIPT, receipt)
    return {"model": workspace / DESTINATIONS["model.onnx"],
            "checkpoint": workspace / DESTINATIONS["model.pt"],
            "report": workspace / DESTINATIONS["report.json"],
            "base_card": workspace / BASE_CARD, "receipt": workspace / RECEIPT}
