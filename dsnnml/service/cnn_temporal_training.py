"""Controlled CNN/LSTM training, checkpoint recovery and live events."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from dsnnml.domain.cnn_temporal_training import resolved_training_parameters
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.checkpoint_integrity import inspect_checkpoint
from dsnnml.service.cnn_temporal_source import _hash
from dsnnml.service.cnn_temporal_stage import prepare_cnn_temporal_stage
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
from dsnnml.training.cnn_temporal_training import (
    fit_cnn_temporal,
    training_context,
)
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore


@dataclass(frozen=True)
class CnnTemporalTrainingResult:
    stage: object
    fit: object
    checkpoint_manifest: Path
    resume_source_job_id: object = None


def _load(store, root, *, batch_interval=0):
    remaining = MAX_SNAPSHOT_BYTES + 1
    def consume(size):
        nonlocal remaining
        remaining -= size
        if remaining < 0:
            raise ValueError("CNN temporal checkpoint exceeds read budget")
    observed = set()

    def guard(path):
        observed.add(path)
        require_independent_path(path)

    try:
        path, manifest, status = inspect_checkpoint(root, store.component, store.node_id,
            store.execution_fingerprint, consume=consume, read_guard=guard)
    finally:
        # Integrity status codes must not hide a maintenance refusal.
        for visited in observed:
            require_independent_path(visited)
    if path is None:
        raise ValueError("CNN temporal checkpoint cannot be restored: " + status)
    try:
        raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING", read_guard=guard)
    finally:
        for visited in observed:
            require_independent_path(visited)
    if hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("CNN temporal checkpoint changed while reading")
    payload = decode_snapshot_bytes(raw)
    keys = {"schema_version", "kind", "component", "node_id", "execution_fingerprint", "completed_epoch", "training"}
    if batch_interval:
        keys.add("completed_batches")
    if (not isinstance(payload, dict) or set(payload) != keys
            or any(payload[key] != manifest[key] for key in keys - {"training"})
            or not isinstance(payload["training"], dict)
            or payload["training"].get("completed_epoch") != payload["completed_epoch"]):
        raise ValueError("invalid CNN temporal checkpoint envelope")
    training = payload["training"]
    if type(payload["completed_epoch"]) is not int or payload["completed_epoch"] < 0:
        raise ValueError("invalid CNN temporal checkpoint epoch")
    if batch_interval:
        counts = (manifest.get("completed_batches"), payload.get("completed_batches"), training.get("completed_batches"))
        if (any(type(count) is not int or count < 0 for count in counts)
                or len(set(counts)) != 1 or training.get("schema") != "cnn-temporal-batch-v1"
                or type(training.get("checkpoint_interval_batches")) is not int
                or training["checkpoint_interval_batches"] != batch_interval):
            raise ValueError("invalid CNN temporal checkpoint batch envelope")
    elif "completed_batches" in manifest or "completed_batches" in training:
        raise ValueError("CNN temporal epoch recovery cannot restore batch progress")
    return payload["training"]


def run_cnn_temporal_training(parent, workspace, artifact, parameters, training, *, expected_source_identity,
                              extraction_batch_size=16, expected_artifact_sha256=None,
                              resume_from_run=None, cancellation_token=None, require_completed=False, event_context=None,
                              fresh_order_id=None, checkpoint_interval_batches=0, device="cpu"):
    """Worker-only entry; no job registration, public export or global fallback.

    An explicit sibling source wins; missing/corrupt sources never start fresh.
    Current Run checkpoints auto-resume; a complete budget avoids new updates.
    Positive intervals persist complete Adam updates as well as full epochs.
    Successful checkpoints are retained; event completion is not Run completion.
    """
    budget = resolved_training_parameters(training, checkpoint_interval_batches)
    interval = budget["checkpoint_interval_batches"]
    stage = prepare_cnn_temporal_stage(parent, workspace, artifact, parameters,
        expected_source_identity=expected_source_identity, extraction_batch_size=extraction_batch_size,
        expected_artifact_sha256=expected_artifact_sha256, cancellation_token=cancellation_token)
    workspace = stage.artifact_path.parent
    root = workspace / "cnn_temporal_training"
    if root.resolve() != root.absolute():
        raise ValueError("CNN temporal checkpoint directory must not be redirected")
    source_root = root
    if resume_from_run is not None:
        if (not isinstance(resume_from_run, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", resume_from_run)
                or resume_from_run in {workspace.name, Path(parent).name}):
            raise ValueError("invalid explicit CNN temporal resume Run")
        if root.exists() and any(root.iterdir()):
            raise ValueError("explicit resume conflicts with current Run checkpoint")
        source_root = workspace.parent / resume_from_run / "cnn_temporal_training"
    requested = resume_from_run is not None or (root.exists() and any(root.iterdir()))
    context = training_context(stage, budget, fresh_order_id=fresh_order_id,
                               checkpoint_interval_batches=interval, device=device)
    store = RunCheckpointStore(root, component="LSTMBlackbox", node_id="cnn_temporal_lstm",
                               execution_fingerprint=_hash(context), write_guard=require_independent_path)
    resume = _load(store, source_root, batch_interval=interval) if requested else None
    if require_completed and (resume is None or resume.get("completed_epoch") != budget["epochs"]
                              or resume.get("completed_batches", 0) != 0):
        raise ValueError("CNN temporal committed delivery requires a fully completed training checkpoint")
    def check(point):
        if cancellation_token is not None:
            cancellation_token.raise_if_requested(point)
    event_path = workspace / "events.jsonl"
    if event_path.resolve() != event_path.absolute():
        raise ValueError("CNN temporal event log must not be redirected")
    with TrainingLogger(event_path, job_id=workspace.name, subject_id=workspace.name,
                        mode="a", context=event_context or {"component": "LSTMBlackbox"}) as log:
        def start(model, completed):
            log.run_start(epochs=budget["epochs"], lr=budget["lr"], device=device,
                num_params=sum(p.numel() for p in model.parameters()),
                output_variables=stage.data.parameters["target_variables"],
                resume_supported=True, resume_granularity="completed_batch" if interval else "epoch",
                resumed_from_epoch=completed, resumed_from_batch=resume.get("completed_batches", 0) if resume else 0,
                checkpoint_interval_batches=interval,
                resume_status="restored" if resume is not None else "not_requested",
                resume_source_job_id=resume_from_run or (workspace.name if resume is not None else None),
                training_complete=completed == budget["epochs"],
                loss_space="standardized_target_mse")
        def save(payload):
            check("cnn_temporal_before_checkpoint")
            store.save({"training": payload}, completed_epoch=payload["completed_epoch"],
                       **({"completed_batches": payload["completed_batches"]} if interval else {}))
        def epoch(payload):
            save(payload)
            log.epoch({**payload["history"][-1], "lr": budget["lr"]})
        fit = fit_cnn_temporal(stage, budget, resume=resume, on_epoch=epoch, on_start=start, check=check,
                               fresh_order_id=fresh_order_id, checkpoint_interval_batches=interval,
                               on_batch=save if interval else None, device=device)
        if resume_from_run is not None and fit.resumed_from_epoch == budget["epochs"]:
            # Re-homing a completed checkpoint is not a newly trained epoch.
            save(resume)
        log.run_end(best_epoch=fit.best_epoch, best_val_loss=fit.history[fit.best_epoch - 1]["val_loss"],
                    resumed_from_epoch=fit.resumed_from_epoch, completed_epoch=budget["epochs"],
                    resumed_from_batch=fit.resumed_from_batch, checkpoint_interval_batches=interval,
                    training_complete=True)
    return CnnTemporalTrainingResult(stage, fit, store.manifest_path,
                                     resume_from_run or (workspace.name if resume is not None else None))
