"""Own ordinary CPU epoch persistence; never search unrelated Run checkpoints."""

from copy import deepcopy

from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.s3_temporal_pod_recovery import _canonical
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.temporal_field_training import train_temporal_coefficients


def _strict_identity(run_id, training_id, source_claim=None, pretraining_claim=None):
    if source_claim is not None and pretraining_claim is not None:
        raise ValueError("temporal checkpoint cannot mix trained and unstarted direct sources")
    return {"contract": "s3-temporal-checkpoint-v1", "run_id": run_id, "training_id": training_id,
            **({"source_checkpoint": deepcopy(source_claim)} if source_claim is not None else {}),
            **({"source_pretraining": deepcopy(pretraining_claim)} if pretraining_claim is not None else {})}


def train_ordinary_temporal(context, data, projection, parameters, check):
    runtime = context.runtime
    identity = runtime.metadata["temporal_training_id"]
    strict = runtime.metadata.get("s3_strict_resume") is True
    interval = parameters.get("checkpoint_interval_batches", 0)
    source_id = runtime.metadata.get("resume_source_run_id") or ""
    source_claim = deepcopy(runtime.metadata.get("s3_temporal_checkpoint_claim"))
    phase_claim = deepcopy(runtime.metadata.get("s3_temporal_pretraining_claim"))
    if phase_claim is not None and (not strict or not source_id or source_claim is not None):
        raise ValueError("temporal pretraining requires strict explicit unstarted source only")
    if strict and source_id and type(source_claim) is not dict and phase_claim is None:
        raise ValueError("ordinary temporal direct checkpoint observation is required")
    physical_source, import_check = source_id, None
    if strict and source_claim is not None and source_claim.get("run_id") != source_id:
        from dsnnml.service.temporal_trained_import import prepare_source

        physical_source, _, import_check = prepare_source(context)
    def recheck_source():
        if import_check is not None:
            import_check()
        if phase_claim is not None:
            from dsnnml.service.temporal_pretraining_execution import require_pretraining

            require_pretraining(context)
            return None
        if strict and source_id:
            from dsnnml.service.temporal_checkpoint_provenance import verify_source

            return verify_source(context, physical_source, source_claim, check)
        if strict and source_claim is not None:
            raise ValueError("ordinary temporal fresh Run cannot carry checkpoint observation")
        return None

    recheck_source()
    store = RunCheckpointStore(runtime.workspace_path("checkpoints/in_progress"), component=context.component,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
        write_guard=require_independent_path, read_guard=require_independent_path)
    def load(root):
        if strict:
            from dsnnml.service.temporal_checkpoint_provenance import load_progress

            return load_progress(context, root, interval, check)
        return store.load(root)

    saved, status = load(store.root)
    used_source = runtime.run_id if saved is not None else ""
    if saved is None and status != "manifest_not_found":
        raise ValueError("ordinary temporal local epoch integrity failed: " + status)
    if saved is None and source_id and phase_claim is None:
        progress = runtime.sibling_workspace(physical_source) / "checkpoints/in_progress"
        saved, status = load(progress)
        if status == "source_missing" and not progress.exists() and not progress.is_symlink() and progress.resolve() == progress.absolute():
            status = "manifest_not_found"
        if saved is None and (strict or interval or status != "manifest_not_found"):
            raise ValueError("ordinary temporal source epoch integrity failed: " + status)
        used_source = physical_source if saved is not None else ""
    recheck_source()
    inherited = (saved.get("s3_temporal_checkpoint", {}).get("source_checkpoint")
                 if saved is not None and type(saved.get("s3_temporal_checkpoint")) is dict else None)
    expected_claim = source_claim if used_source == runtime.run_id else inherited
    inherited_phase = (saved.get("s3_temporal_checkpoint", {}).get("source_pretraining")
                       if saved is not None and type(saved.get("s3_temporal_checkpoint")) is dict else None)
    expected_phase = phase_claim if used_source == runtime.run_id else inherited_phase
    if strict and saved is not None and _canonical(saved.get("s3_temporal_checkpoint")) != _canonical(
            _strict_identity(used_source, identity, expected_claim, expected_phase)):
        raise ValueError("ordinary temporal checkpoint Run identity differs or is missing")
    if saved is not None and (not isinstance(saved.get("ordinary_state"), dict)
            or saved["completed_epoch"] != saved["ordinary_state"].get("completed_epoch")):
        raise ValueError("ordinary temporal epoch envelope disagrees with state")
    if interval and saved is not None and saved.get("completed_batches") != saved["ordinary_state"].get("completed_batches"):
        raise ValueError("ordinary temporal batch envelope disagrees with state")
    if (strict and source_id and source_claim is not None and saved is not None and
            (saved["completed_epoch"], saved.get("completed_batches", 0)) <
            (source_claim["completed_epoch"], source_claim["completed_batches"])):
        raise ValueError("ordinary temporal progress moved backwards from admitted parent")
    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id,
            subject_id=context.envelope.graph_id, context={"stage_id": context.stage_id,
            "node_id": context.node_id, "component": context.component}, mode="a") as log:
        def persist(payload):
            recheck_source()
            envelope = {"ordinary_state": payload}
            if strict:
                envelope["s3_temporal_checkpoint"] = _strict_identity(runtime.run_id, identity, source_claim, phase_claim)
            store.save(envelope, completed_epoch=payload["completed_epoch"],
                       **({"completed_batches": payload["completed_batches"]} if interval else {}))

        def epoch(payload):
            persist(payload)
            log.epoch({**payload["history"][-1], "lr": parameters.get("lr", .001)})

        fit = train_temporal_coefficients(data, projection, **parameters, device=runtime.device, check=check,
            training_id=identity, resume=saved["ordinary_state"] if saved is not None else None,
            on_epoch=epoch, on_resume=persist, on_batch=persist if interval else None)
        recheck_source()
        resumed = fit.resumed_from_epoch or fit.resumed_from_batch
        log.run_end(best_epoch=fit.best_epoch, best_val_loss=fit.history[fit.best_epoch - 1]["val_loss"],
                    stopped_early=False, resumed_from_epoch=fit.resumed_from_epoch,
                    resumed_from_batch=fit.resumed_from_batch,
                    resume_source_job_id=used_source if resumed else "")
    return fit, {"resume_supported": True, "resumed_from_epoch": fit.resumed_from_epoch,
                 "resumed_from_batch": fit.resumed_from_batch, "checkpoint_interval_batches": interval,
                 "resume_source_job_id": used_source if resumed else "",
                 **({"pretraining_source_job_id": source_id} if phase_claim is not None else {})}
