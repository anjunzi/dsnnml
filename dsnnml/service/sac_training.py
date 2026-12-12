"""Owned CPU SAC episode persistence; never load policy.pt for recovery."""

import re

from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def _load(store, root):
    from dsnnml.service.checkpoint_integrity import read_manifest

    manifest_path = root / store.manifest_path.name
    manifest, _ = read_manifest(manifest_path, read_guard=require_independent_path)
    # Metadata parsing converts read errors into statuses; maintenance refusal
    # must still propagate rather than look like an absent checkpoint.
    require_independent_path(manifest_path)
    if manifest is not None:
        size = manifest.get("size_bytes")
        if type(size) is not int or not 0 < size <= 64 * 1024 * 1024:
            raise ValueError("SAC episode checkpoint exceeds bounded file budget")
    return store.load(root, read_guard=require_independent_path)


def validate_progress_envelope(saved, interval):
    """Generic store epoch/batch counters represent SAC episodes/steps only here."""
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid SAC checkpoint step interval")
    state = saved.get("sac_state")
    if (not isinstance(state, dict) or type(saved.get("completed_epoch")) is not int
            or saved["completed_epoch"] != state.get("completed_episode")):
        raise ValueError("SAC checkpoint envelope differs from completed episode")
    if interval:
        counts = (saved.get("completed_batches"), state.get("completed_steps"))
        if (any(type(value) is not int or value < 0 for value in counts) or counts[0] != counts[1]
                or type(state.get("checkpoint_interval_steps")) is not int
                or state["checkpoint_interval_steps"] != interval):
            raise ValueError("invalid SAC complete-step envelope")
    elif "completed_batches" in saved or "completed_steps" in state:
        raise ValueError("SAC complete-episode envelope cannot contain partial steps")


def train_sac(context, environment, check, *, on_selected_weights=None, checkpoint_interval_steps=0):
    from dsnnml.training.sac_offline import fit_sac

    runtime = context.runtime
    interval = checkpoint_interval_steps
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid SAC checkpoint step interval")
    if runtime is None or runtime.device != "cpu":
        raise ValueError("SAC episode service requires an owned CPU runtime")
    configured = context.parameters.get("checkpoint_interval_steps", 0)
    if type(configured) is not int or configured < 0 or (interval and configured and interval != configured):
        raise ValueError("invalid or conflicting SAC checkpoint step interval")
    interval = interval or configured
    training_id = runtime.metadata.get("sac_training_id")
    if (not isinstance(training_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", training_id) is None):
        raise ValueError("SAC episode service requires an owned training identity")
    store = RunCheckpointStore(runtime.workspace_path("checkpoints/in_progress"), component=context.component,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
        write_guard=require_independent_path)
    saved, status = _load(store, store.root)
    used_source = runtime.run_id if saved is not None else ""
    if saved is None and status != "manifest_not_found":
        raise ValueError("SAC local episode integrity failed: " + status)
    source_id = runtime.metadata.get("resume_source_run_id") or ""
    if saved is None and source_id:
        saved, status = _load(store, runtime.sibling_workspace(source_id) / "checkpoints/in_progress")
        if saved is None:
            raise ValueError("SAC direct source episode required: " + status)
        used_source = source_id
    if saved is not None:
        validate_progress_envelope(saved, interval)
    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id,
            subject_id=context.envelope.graph_id, context={"stage_id": context.stage_id,
            "node_id": context.node_id, "component": context.component}, mode="a") as log:
        def persist(payload):
            # Generic store generation counter; SAC payload/report use completed_episode.
            store.save({"sac_state": payload}, completed_epoch=payload["completed_episode"],
                       **({"completed_batches": payload["completed_steps"]} if interval else {}))

        def episode(payload):
            persist(payload)
            log.epoch({"epoch": payload["completed_episode"], "episode": payload["completed_episode"],
                       "updates": payload["updates"], "recovery_granularity": "completed_episode"})

        policy, report = fit_sac(environment, context.parameters, device=runtime.device, check=check,
            training_id=training_id, resume=saved["sac_state"] if saved else None,
            on_episode=episode, on_resume=persist, on_selected_weights=on_selected_weights,
            checkpoint_interval_steps=interval, on_step=persist if interval else None)
        report["resume_source_job_id"] = used_source if saved is not None else ""
        log.run_end(best_epoch=report["best_episode"], best_val_loss=None, stopped_early=False,
                    best_episode=report["best_episode"], recovery_granularity=report["recovery_granularity"],
                    resumed_from_step=report.get("resumed_from_step", 0), checkpoint_interval_steps=interval,
                    resumed_from_episode=report["resumed_from_episode"], resume_source_job_id=report["resume_source_job_id"])
    return policy, report
