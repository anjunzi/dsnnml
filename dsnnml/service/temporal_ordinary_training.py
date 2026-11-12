"""Own ordinary CPU epoch persistence; never search unrelated Run checkpoints."""

from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.temporal_field_training import train_temporal_coefficients


def train_ordinary_temporal(context, data, projection, parameters, check):
    runtime = context.runtime
    identity = runtime.metadata["temporal_training_id"]
    interval = parameters.get("checkpoint_interval_batches", 0)
    store = RunCheckpointStore(runtime.workspace_path("checkpoints/in_progress"), component=context.component,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id)
    saved, status = store.load(store.root)
    used_source = runtime.run_id if saved is not None else ""
    if saved is None and status != "manifest_not_found":
        raise ValueError("ordinary temporal local epoch integrity failed: " + status)
    source_id = runtime.metadata.get("resume_source_run_id") or ""
    if saved is None and source_id:
        progress = runtime.sibling_workspace(source_id) / "checkpoints/in_progress"
        saved, status = store.load(progress)
        if status == "source_missing" and not progress.exists() and not progress.is_symlink() and progress.resolve() == progress.absolute():
            status = "manifest_not_found"
        if saved is None and (interval or status != "manifest_not_found"):
            raise ValueError("ordinary temporal source epoch integrity failed: " + status)
        used_source = source_id if saved is not None else ""
    if saved is not None and (not isinstance(saved.get("ordinary_state"), dict)
            or saved["completed_epoch"] != saved["ordinary_state"].get("completed_epoch")):
        raise ValueError("ordinary temporal epoch envelope disagrees with state")
    if interval and saved is not None and saved.get("completed_batches") != saved["ordinary_state"].get("completed_batches"):
        raise ValueError("ordinary temporal batch envelope disagrees with state")
    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id,
            subject_id=context.envelope.graph_id, context={"stage_id": context.stage_id,
            "node_id": context.node_id, "component": context.component}, mode="a") as log:
        def persist(payload):
            store.save({"ordinary_state": payload}, completed_epoch=payload["completed_epoch"],
                       **({"completed_batches": payload["completed_batches"]} if interval else {}))

        def epoch(payload):
            persist(payload)
            log.epoch({**payload["history"][-1], "lr": parameters.get("lr", .001)})

        fit = train_temporal_coefficients(data, projection, **parameters, device=runtime.device, check=check,
            training_id=identity, resume=saved["ordinary_state"] if saved is not None else None,
            on_epoch=epoch, on_resume=persist, on_batch=persist if interval else None)
        resumed = fit.resumed_from_epoch or fit.resumed_from_batch
        log.run_end(best_epoch=fit.best_epoch, best_val_loss=fit.history[fit.best_epoch - 1]["val_loss"],
                    stopped_early=False, resumed_from_epoch=fit.resumed_from_epoch,
                    resumed_from_batch=fit.resumed_from_batch,
                    resume_source_job_id=used_source if resumed else "")
    return fit, {"resume_supported": True, "resumed_from_epoch": fit.resumed_from_epoch,
                 "resumed_from_batch": fit.resumed_from_batch, "checkpoint_interval_batches": interval,
                 "resume_source_job_id": used_source if resumed else ""}
