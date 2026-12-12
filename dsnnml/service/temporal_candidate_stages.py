"""Internal same-grid candidate stages; public graph/API gates remain separate."""

import copy
import hashlib
import os
import re
import uuid
from dataclasses import replace

import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.temporal_graph import SHAPE
from dsnnml.domain.temporal_incremental import temporal_candidate_nodes
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
from dsnnml.service.temporal_candidate_runtime import open_prepared_temporal_candidate
from dsnnml.service.temporal_field_execution import (
    _cancel,
    _deliver,
    _directory,
    _reference,
    _stage_outputs,
)
from dsnnml.service.temporal_snapshot import validate_temporal_snapshot
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.temporal_candidate import fit_temporal_candidate
from dsnnml.training.temporal_candidate_identity import temporal_inherited_evidence
from dsnnml.training.temporal_field_artifact import save_temporal_candidate
from dsnnml.training.temporal_field_training import temporal_source_identity


def _candidate(context):
    runtime = context.runtime
    value = runtime.metadata.get("temporal_candidate") if runtime else None
    if (runtime is None or runtime.metadata.get("execution_shape") != SHAPE or not isinstance(value, dict)
            or set(value) != {"candidate_id", "recipe"} or not isinstance(value.get("candidate_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value["candidate_id"])):
        raise ValueError("temporal candidate requires owned runtime identity and recipe")
    graph = ModelGraph.from_dict(value["recipe"])
    nodes = temporal_candidate_nodes(graph)
    node = next((node for node in nodes if node.component == context.component), None)
    if (node is None or node.node_id != context.node_id or node.parameters != context.parameters
            or set(context.inputs) != set(node.input_ports) or context.envelope is None
            or set(context.envelope.output_ports) != set(node.output_ports)
            or runtime.metadata.get("data_parameters") != graph.metadata["temporal_data"]):
        raise ValueError("temporal candidate runtime does not match recipe")
    return value


def _read_upstream(context, value):
    from dsnnml.inference.storage_scope import require_independent_path

    ref = context.inputs["coefficients"]
    path = ref.local_uri_path()
    if path is not None:
        require_independent_path(path)
    path = ref.local_path(verify_checksum=False)
    if (path is None or ref.kind != "stage_output" or ref.format != "pytorch"
            or ref.metadata.get("candidate_id") != value["candidate_id"]):
        raise ValueError("temporal candidate requires its own upstream stage")
    path.absolute().relative_to(context.runtime.local_workspace())
    raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING",
                     read_guard=require_independent_path)
    if ref.checksum != "sha256:" + hashlib.sha256(raw).hexdigest():
        raise ValueError("temporal candidate stage checksum mismatch")
    payload = decode_snapshot_bytes(raw)
    require_independent_path(path)
    return ref, payload


def _result(context, value, prepared, path, port, *, resumed=0, source_id="", resumed_batch=0):
    ref = _reference(context, path, prepared.data, prepared.parent.basis_identity, port=port)
    extra = {"candidate_id": value["candidate_id"], "incremental": copy.deepcopy(prepared.lineage),
             "resumed_from_epoch": resumed, "resume_source_job_id": source_id,
             "resumed_from_batch": resumed_batch,
             "checkpoint_interval_batches": prepared.budget.get("checkpoint_interval_batches", 0)}
    ref = replace(ref, metadata={**ref.metadata, **extra})
    outputs = _stage_outputs(context, ref)
    outputs["stage_state"].update(extra)
    return NodeExecutionResult(artifacts={"checkpoint": str(path)}, output_artifacts={port: ref}, outputs=outputs)


def _pod(context, value, prepared, directory):
    path = directory / "candidate-projection.pt"
    payload = {"schema": "temporal-candidate-projection-v1", "candidate_id": value["candidate_id"],
               "lineage": prepared.lineage, "source_identity": temporal_source_identity(prepared.data),
               "basis_identity": prepared.parent.basis_identity,
               "state_dict": {k: v.detach().cpu().clone() for k, v in prepared.parent.model.pod.state_dict().items()},
               "fit_report": copy.deepcopy(prepared.parent.pod_report)}
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        torch.save(payload, temporary)
        _cancel(context, "temporal_candidate_pod_publish")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return _result(context, value, prepared, path, "coefficients")


def _network(context, value, prepared, directory):
    from dsnnml.inference.storage_scope import require_independent_path

    ref, projection = _read_upstream(context, value)
    expected = prepared.parent.model.pod.state_dict()
    if (not isinstance(projection, dict) or set(projection) != {"schema", "candidate_id", "lineage", "source_identity",
                                                               "basis_identity", "state_dict", "fit_report"}
            or projection["schema"] != "temporal-candidate-projection-v1"
            or projection["candidate_id"] != value["candidate_id"] or projection["lineage"] != prepared.lineage
            or projection["source_identity"] != temporal_source_identity(prepared.data)
            or projection["basis_identity"] != prepared.parent.basis_identity
            or projection["fit_report"] != prepared.parent.pod_report or not isinstance(projection["state_dict"], dict)
            or set(projection["state_dict"]) != set(expected)
            or any(not isinstance(projection["state_dict"][k], torch.Tensor)
                   or not torch.equal(projection["state_dict"][k], v) for k, v in expected.items())):
        raise ValueError("temporal candidate POD stage disagrees with frozen parent")
    runtime = context.runtime
    interval = prepared.budget.get("checkpoint_interval_batches", 0)
    progress_root = runtime.workspace_path("checkpoints/in_progress")
    require_independent_path(progress_root)
    store = RunCheckpointStore(progress_root, component=context.component,
                               node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
                               write_guard=require_independent_path)
    saved, status = store.load(store.root, read_guard=require_independent_path)
    used_source = runtime.run_id if saved is not None else ""
    if saved is None and status != "manifest_not_found":
        raise ValueError("temporal candidate local epoch failed integrity: " + status)
    source_id = runtime.metadata.get("resume_source_run_id") or ""
    if source_id:
        progress = runtime.sibling_workspace(source_id) / "checkpoints/in_progress"
        saved, status = store.load(progress, read_guard=require_independent_path)
        if saved is None:
            raise ValueError("temporal candidate source epoch failed integrity: " + status)
        used_source = source_id if saved is not None else ""
    if saved is not None and (not isinstance(saved.get("candidate_state"), dict)
                              or saved["completed_epoch"] != saved["candidate_state"].get("completed_epoch")):
        raise ValueError("temporal candidate epoch envelope disagrees with state")
    if interval and saved is not None and saved.get("completed_batches") != saved["candidate_state"].get("completed_batches"):
        raise ValueError("temporal candidate batch envelope disagrees with state")

    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id, subject_id=context.envelope.graph_id,
                        context={"stage_id": context.stage_id, "node_id": context.node_id, "component": context.component}, mode="a") as log:
        log.run_start(**prepared.budget, device=runtime.device, model="same-grid-temporal-candidate",
                      num_params=sum(p.numel() for p in prepared.parent.model.parameters()),
                      output_variables=list(prepared.parent.field_variables), normalization_policy="frozen_parent_pod_coefficient_normalization")

        def persist_batch(payload):
            store.save({"candidate_state": payload}, completed_epoch=payload["completed_epoch"],
                       **({"completed_batches": payload["completed_batches"]} if interval else {}))

        def persist(payload):
            persist_batch(payload)
            log.epoch({**payload["history"][-1], "lr": prepared.budget["lr"]})

        result = fit_temporal_candidate(prepared.parent, prepared.parent_evidence, prepared.data, **prepared.budget,
                                        device=runtime.device, candidate_id=value["candidate_id"],
                                        resume=saved["candidate_state"] if saved is not None else None,
                                        on_epoch=persist, on_batch=persist_batch if interval else None,
                                        check=lambda point: _cancel(context, point))
        resumed = result.resumed_from_epoch or result.resumed_from_batch
        if resumed and used_source != runtime.run_id and not store.manifest_path.exists():
            persist_batch(saved["candidate_state"])
        log.run_end(best_epoch=result.best_epoch, best_val_loss=result.history[result.best_epoch - 1]["val_loss"],
                    stopped_early=False, resumed_from_epoch=result.resumed_from_epoch,
                    resumed_from_batch=result.resumed_from_batch, resume_source_job_id=used_source)
    path = directory / "model.pt"
    _cancel(context, "temporal_candidate_before_native_publish")
    save_temporal_candidate(result, prepared.parent, prepared.parent_evidence, prepared.data, path,
                             node_id=context.node_id, execution_fingerprint=context.execution_fingerprint)
    return _result(context, value, prepared, path, "predicted_coefficients", resumed=result.resumed_from_epoch,
                    source_id=used_source if resumed else "", resumed_batch=result.resumed_from_batch)


def _decoder(context, value, prepared, directory):
    ref, payload = _read_upstream(context, value)
    _, network, _ = temporal_candidate_nodes(ModelGraph.from_dict(value["recipe"]))
    fit = validate_temporal_snapshot(payload, node_id=network.node_id,
                                     execution_fingerprint=ref.metadata.get("execution_fingerprint"),
                                     check=lambda: _cancel(context, "temporal_candidate_decoder_snapshot"))
    evidence = temporal_inherited_evidence(prepared.parent, prepared.parent_evidence, prepared.data)
    fixed = dict(prepared.parent.model.named_buffers())
    actual = dict(fit.model.named_buffers())
    from dsnnml.domain.temporal_design import model_temporal_definitions

    if model_temporal_definitions(fit.model) != model_temporal_definitions(prepared.parent.model):
        raise ValueError("temporal candidate final definitions differ from parent")
    if (payload["training_evidence"] != evidence or ref.metadata.get("incremental") != prepared.lineage
            or fit.basis_identity != prepared.parent.basis_identity
            or fit.field_variables != prepared.parent.field_variables or fit.point_ids != prepared.parent.point_ids
            or fit.model.sequence_length != prepared.parent.model.sequence_length
            or vars(fit.model.network.config) != vars(prepared.parent.model.network.config)
            or len(fit.history) != prepared.budget["epochs"] or set(fixed) != set(actual)
            or any(not torch.equal(value, actual[key]) for key, value in fixed.items())):
        raise ValueError("temporal candidate decoder lineage/evidence mismatch")
    details = {"training_evidence": evidence, "lineage": prepared.lineage,
               "resumed_from_epoch": ref.metadata.get("resumed_from_epoch", 0),
               "resumed_from_batch": ref.metadata.get("resumed_from_batch", 0),
               "checkpoint_interval_batches": ref.metadata.get("checkpoint_interval_batches", 0),
               "resume_source_job_id": ref.metadata.get("resume_source_job_id", "")}
    assessment = None
    if "assessment" in prepared.incremental:
        from dsnnml.inference.storage_scope import require_independent_path
        from dsnnml.service.temporal_candidate_assessment import compare_temporal_models

        spec = prepared.incremental
        parent_model = _read_file(context.runtime.local_workspace().parent / spec["parent_job_id"] / "onnx/blackbox_step.onnx",
                                  MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING",
                                  read_guard=require_independent_path)
        if hashlib.sha256(parent_model).hexdigest() != spec["model_sha256"]:
            raise ValueError("temporal parent ONNX changed before assessment")

        def assessment(candidate_model):
            return compare_temporal_models(parent_model, candidate_model, spec["assessment"],
                                            context.runtime.metadata["data_parameters"], parent_fit=prepared.parent,
                                            check=lambda point: _cancel(context, point))

    return _deliver(context, prepared.data, fit, directory, candidate_details=details, assessment_callback=assessment,
                     evaluation_batch_size=prepared.budget["batch_size"])


def execute_temporal_candidate_node(context):
    value = _candidate(context)
    source = ArtifactRef.from_value(context.runtime.metadata.get("source_artifact"))
    if context.component == "PODReducer" and context.inputs["snapshots"].to_dict() != source.to_dict():
        raise ValueError("temporal candidate POD source disagrees with runtime")
    with open_prepared_temporal_candidate(context.runtime.local_workspace(), value["recipe"], source.to_dict(),
                                          check=lambda point: _cancel(context, point)) as prepared:
        directory = _directory(context)
        handler = {"PODReducer": _pod, "LSTMBlackbox": _network, "PODDecoder": _decoder}[context.component]
        return handler(context, value, prepared, directory)
