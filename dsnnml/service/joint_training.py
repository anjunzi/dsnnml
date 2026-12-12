"""Direct-source CPU joint progress persistence, separate from inference artifacts."""

from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def train_joint(context, data, check):
    from dsnnml.training.joint_temporal import fit_joint_temporal

    runtime = context.runtime
    parameters = dict(context.parameters)
    interval = parameters.pop("checkpoint_interval_batches", 0)
    store = RunCheckpointStore(runtime.workspace_path("checkpoints/in_progress"), component=context.component,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
        write_guard=require_independent_path, read_guard=require_independent_path)
    saved, status = store.load(store.root)
    used_source = runtime.run_id if saved is not None else ""
    if saved is None and status != "manifest_not_found":
        raise ValueError("joint local epoch integrity failed: " + status)
    source_id = runtime.metadata.get("resume_source_run_id") or ""
    if saved is None and source_id:
        progress = runtime.sibling_workspace(source_id) / "checkpoints/in_progress"
        saved, status = store.load(progress)
        if status == "source_missing" and not progress.exists() and not progress.is_symlink() and progress.resolve() == progress.absolute():
            status = "manifest_not_found"
        if saved is None and (interval or status != "manifest_not_found"):
            raise ValueError("joint source epoch integrity failed: " + status)
        used_source = source_id if saved is not None else ""
    if saved is not None:
        state = saved.get("joint_state")
        if (not isinstance(state, dict) or not isinstance(state.get("progress"), dict)
                or saved["completed_epoch"] != state["progress"].get("completed_epoch")):
            raise ValueError("joint epoch envelope differs from training state")
        if interval and saved.get("completed_batches") != state["progress"].get("completed_batches"):
            raise ValueError("joint batch envelope differs from training state")
    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id,
            subject_id=context.envelope.graph_id, context={"stage_id": context.stage_id,
            "node_id": context.node_id, "component": context.component}, mode="a") as log:
        def persist(payload):
            store.save({"joint_state": payload}, completed_epoch=payload["progress"]["completed_epoch"],
                       **({"completed_batches": payload["progress"]["completed_batches"]} if interval else {}))

        def epoch(payload):
            persist(payload)
            log.epoch({**payload["progress"]["history"][-1], "lr": context.parameters.get("lr", .001)})

        fit = fit_joint_temporal(data, parameters, device=runtime.device, check=check,
            training_id=runtime.metadata["joint_training_id"], resume=saved["joint_state"] if saved else None,
            on_epoch=epoch, on_resume=persist, checkpoint_interval_batches=interval,
            on_batch=persist if interval else None)
        resumed = fit.resumed_from_epoch or fit.resumed_from_batch
        log.run_end(best_epoch=fit.best_epoch, best_val_loss=fit.history[fit.best_epoch - 1]["val_loss"],
            stopped_early=False, resumed_from_epoch=fit.resumed_from_epoch,
            resumed_from_batch=fit.resumed_from_batch, resume_source_job_id=used_source if resumed else "")
    return fit, {"resume_supported": True, "resumed_from_epoch": fit.resumed_from_epoch,
                 "resumed_from_batch": fit.resumed_from_batch, "checkpoint_interval_batches": interval,
                 "resume_source_job_id": used_source if resumed else ""}
