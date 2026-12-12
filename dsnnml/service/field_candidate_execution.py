"""CPU candidate worker and the production node adapter; success cleanup is task-owned."""
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.models.field_surrogate import FieldSurrogateStepWrapper
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.field_candidate_assessment import (
    compare_field_models,
    evaluate_field_model,
    open_field_assessment_data,
    validate_field_assessment_files,
)
from dsnnml.service.field_candidate_runtime import open_prepared_field_candidate
from dsnnml.service.field_candidate_snapshot import save_field_candidate_snapshot
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, _stage_snapshot_location
from dsnnml.training.field_candidate import fit_field_candidate
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def execute_field_candidate(workspace, recipe, artifact, *, candidate_id, node_id, execution_fingerprint,
                            resume_source_job_id="", model_path="onnx/field_candidate_step.onnx",
                            logger=None, check=lambda point: None):
    """Persist full epochs before publication; retain them for delivery retries.

    Caller provides an owned Run and stable order-scoped candidate ID. It must
    mark a successful task and clear temporary epochs only after all artifacts
    and assessment are committed. This helper intentionally never clears them.
    Assessment is read exclusively from the immutable incremental recipe and
    its files are checked before creating progress directories or training.
    CPU-only; the node adapter supplies task identity, never inferred parent approval.
    """
    workspace = Path(workspace).absolute()
    if (workspace.resolve() != workspace or not isinstance(candidate_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id) is None
            or not isinstance(execution_fingerprint, str) or re.fullmatch("[0-9a-f]{64}", execution_fingerprint) is None
            or node_id != recipe["nodes"][0]["node_id"]):
        raise ValueError("invalid owned field candidate execution identity")
    if resume_source_job_id and (not isinstance(resume_source_job_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", resume_source_job_id) is None
            or resume_source_job_id == workspace.name):
        raise ValueError("invalid field candidate retry source")
    progress = workspace / "checkpoints" / "field_candidate_in_progress"
    destination = (workspace / model_path).absolute()
    if destination.resolve() != destination or workspace not in destination.parents:
        raise ValueError("field candidate ONNX must stay inside its Run workspace")
    source = workspace.parent / resume_source_job_id if resume_source_job_id else None
    if source is not None and source.resolve() != source:
        raise ValueError("invalid field candidate retry directory")
    check("field_candidate_prepare")
    with open_prepared_field_candidate(workspace, recipe, artifact, check=check) as prepared:
        with open_field_assessment_data(artifact, parent=prepared.parent, stride=prepared.evidence["stride"], check=check):
            pass  # The mandatory held-out evaluation budget is checked before training.
        assessment = prepared.incremental.get("assessment")
        if assessment is not None:
            validate_field_assessment_files(assessment, parent=prepared.parent, stride=prepared.evidence["stride"], check=check)
        require_independent_path(progress)
        store = RunCheckpointStore(progress, component="FieldSurrogate", node_id=node_id,
            execution_fingerprint=execution_fingerprint, run_id=workspace.name, checkpoint_index=CheckpointIndex(workspace.parent))
        saved, status = store.load(progress, read_guard=require_independent_path)
        used_source = workspace.name if saved is not None else ""
        if saved is None and status not in {"manifest_not_found", "source_missing"}:
            raise ValueError("field candidate local progress failed integrity: " + status)
        if saved is None and source is not None:
            saved, status = store.load(source / "checkpoints/field_candidate_in_progress",
                                       read_guard=require_independent_path)
            if saved is None:
                raise ValueError("field candidate retry has no verified complete epoch: " + status)
            used_source = resume_source_job_id
        if saved is not None and (not isinstance(saved.get("candidate_state"), dict)
                or saved["completed_epoch"] != saved["candidate_state"].get("completed_epoch")):
            raise ValueError("field candidate recovery envelope disagrees with epoch state")
        resume = saved["candidate_state"] if saved is not None else None
        resumed_epoch = resume["completed_epoch"] if resume is not None else 0
        if logger is not None:
            logger.run_start(epochs=prepared.budget["epochs"], lr=prepared.budget["lr"], device="cpu",
                num_params=sum(p.numel() for p in prepared.parent.parameters()),
                output_variables=list(prepared.parent.config.field_variables),
                resumed_from_epoch=resumed_epoch, resume_status="restored" if resume else "fresh",
                resume_source_job_id=used_source, candidate_id=candidate_id)

        def persist(payload):
            check("field_candidate_before_epoch_save")
            store.save({"candidate_state": payload}, completed_epoch=payload["completed_epoch"],
                       access_guard=require_independent_path)
            if logger is not None and payload["completed_epoch"] > resumed_epoch:
                logger.epoch(payload["history"][-1])
            check("field_candidate_after_epoch_save")

        result = fit_field_candidate(prepared.parent, prepared.evidence, prepared.arrays, **prepared.budget,
            candidate_id=candidate_id, resume=resume, on_epoch=persist, check=check)
        # Final-epoch restore still republishes into this Run, never reuses a
        # source path as this Run's final artifact.
        if result.resumed_from_epoch == prepared.budget["epochs"]:
            persist(resume)
        native = save_field_candidate_snapshot(workspace / "field_candidate/model.pt", result, prepared.parent,
            prepared.evidence, prepared.fit_report, prepared.arrays, node_id=node_id,
            execution_fingerprint=execution_fingerprint, root_fit=prepared.root_fit,
            check=lambda: check("field_candidate_native"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name("." + destination.name + "." + uuid.uuid4().hex + ".tmp")
        wrapper = FieldSurrogateStepWrapper(result.model).eval()
        try:
            with torch.random.fork_rng(devices=[]):
                torchscript_export(wrapper, wrapper.dummy_inputs(), str(temporary), input_names=wrapper.input_names(),
                                  output_names=wrapper.output_names(), opset_version=18, dynamo=False)
            check("field_candidate_export")
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)

        def read_candidate_model():
            require_independent_path(destination)
            raw = destination.read_bytes()
            require_independent_path(destination)
            return raw

        assessment_report = None
        evaluation = evaluate_field_model(read_candidate_model(), artifact, parent=prepared.parent,
            stride=prepared.evidence["stride"], check=check)
        require_independent_path(destination)
        if assessment is not None:
            parent_path = workspace.parent / prepared.incremental["parent_job_id"]
            path, _, _ = _stage_snapshot_location(parent_path, "FieldSurrogate", "onnx_step_model",
                {"checkpoint_sha256": prepared.incremental["model_sha256"]}, read_guard=require_independent_path)
            raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING",
                             read_guard=require_independent_path)
            if hashlib.sha256(raw).hexdigest() != prepared.incremental["model_sha256"]:
                raise ValueError("field parent ONNX changed before assessment")
            assessment_report = compare_field_models(raw, read_candidate_model(), assessment, parent=prepared.parent,
                                                     stride=prepared.evidence["stride"], check=check)
            require_independent_path(destination)
        report = {"schema_version": "1.0", "component": "FieldSurrogate", "candidate_id": candidate_id,
            "history": result.history, "best_epoch": result.best_epoch, "normalization_policy": result.normalization_policy,
            "parent_identity": result.parent_identity, "dataset_fingerprint": result.dataset_fingerprint,
            "incremental": prepared.incremental, "resumed_from_epoch": result.resumed_from_epoch,
            "resume_source_job_id": used_source if result.resumed_from_epoch else "",
            "assessment": assessment_report, "production_approved": False, "auto_publish": False,
            "evaluation": evaluation, "num_params": sum(p.numel() for p in result.model.parameters()),
            "input_variables": list(result.model.config.cond_variables),
            "output_variables": list(result.model.config.field_variables),
            "checkpoint": str(native), "onnx_step_model": str(destination)}
        card = workspace / "field_candidate/report.json"
        temp_card = card.with_name("." + card.name + "." + uuid.uuid4().hex + ".tmp")
        try:
            temp_card.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            check("field_candidate_report")
            os.replace(temp_card, card)
        finally:
            temp_card.unlink(missing_ok=True)
    check("field_candidate_delivery_complete")
    if logger is not None:
        logger.run_end(best_epoch=result.best_epoch, best_val_loss=min(row["val_loss"] for row in result.history))
    return report


def execute_field_candidate_node(context):
    """Publish standard node artifacts/card from the same immutable order identity."""
    from dsnnml.service.field_candidate_runtime import field_order_identity
    from dsnnml.service.field_surrogate_execution import _cancel, _write_json
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.training.logger import TrainingLogger

    runtime = context.runtime
    if runtime is None or runtime.device != "cpu":
        raise ValueError("FieldSurrogate candidate requires a CPU node runtime")
    order = runtime.metadata["production_order"]
    graph, fingerprint, candidate_id = field_order_identity(order)
    artifact = context.inputs["training_data"]
    if (not candidate_id or fingerprint != context.execution_fingerprint
            or graph.nodes[0].node_id != context.node_id or graph.nodes[0].parameters != context.parameters
            or artifact.to_dict() != order["data_bindings"][context.node_id + ".training_data"]):
        raise ValueError("field candidate node does not match its immutable order")
    workspace = runtime.local_workspace()
    with TrainingLogger(workspace / "events.jsonl", job_id=runtime.run_id, subject_id=runtime.run_id,
            context={"node_id": context.node_id, "stage_id": context.stage_id, "component": context.component}, mode="a") as logger:
        report = execute_field_candidate(workspace, order["recipe_snapshot"], artifact.to_dict(),
            candidate_id=candidate_id, node_id=context.node_id, execution_fingerprint=fingerprint,
            resume_source_job_id=runtime.metadata.get("resume_source_run_id", ""),
            model_path=runtime.metadata["model_path"], logger=logger, check=lambda point: _cancel(context, point))
    from dsnnml.training.evaluation_contract import internal_metric_summary

    metrics = internal_metric_summary(report["evaluation"])
    training = {key: report[key] for key in ("candidate_id", "history", "best_epoch", "normalization_policy",
        "parent_identity", "dataset_fingerprint", "incremental", "resumed_from_epoch", "resume_source_job_id")}
    training.update(mode="incremental_candidate", best_val_loss=min(row["val_loss"] for row in report["history"]),
        resume_status="restored" if report["resumed_from_epoch"] else "fresh")
    artifacts = {key: report[key] for key in ("checkpoint", "onnx_step_model")}
    artifacts["candidate_report"] = str(workspace / "field_candidate/report.json")
    summary = {**metrics, **training, "component": "FieldSurrogate", "delivery_type": "realtime_model",
        "onnx_step_model": report["onnx_step_model"], "production_approved": False, "auto_publish": False,
        "assessment_status": "review_required" if report["assessment"] is not None else "not_requested",
        "stage_results": [{"stage_id": context.stage_id, "node_id": context.node_id,
            "component": context.component, "status": "succeeded", "metrics": metrics}]}
    card = {"schema_version": "1.0", "job_id": runtime.run_id, "subject_id": runtime.run_id,
        "architecture": "FieldSurrogate", "framework": "PyTorch " + torch.__version__,
        "num_params": report["num_params"], "input_variables": report["input_variables"],
        "output_variables": report["output_variables"], "training": training,
        "normalization": {"applied": True, "source": "frozen_parent"}, "evaluation": report["evaluation"],
        "assessment": report["assessment"], "production_approved": False, "auto_publish": False,
        "artifacts": {**artifacts, "event_log": str(workspace / "events.jsonl")}, "extra": summary}
    _write_json(workspace / "card.json", card)
    _cancel(context, "field_candidate_card_complete")
    return NodeExecutionResult(metrics=metrics, artifacts=artifacts, outputs={"summary": summary})
