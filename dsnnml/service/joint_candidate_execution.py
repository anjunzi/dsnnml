"""Joint candidate node adapter behind the dedicated guarded HTTP lifecycle.

The service must supply authoritative runtime/order/parent eligibility. Only the
current Run or its explicit direct retry source can provide progress. No global
index lookup, ancestor search or parent optimizer reuse is performed here.
"""

import hashlib
import json
import re
from copy import deepcopy
from dataclasses import replace

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.joint_incremental import _profile
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.checkpoint_integrity import checkpoint_identity, inspect_checkpoint
from dsnnml.service.joint_parent import read_joint_parent
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
from dsnnml.service.temporal_field_execution import _cancel, _deliver, _directory
from dsnnml.training.joint_candidate import fit_joint_candidate
from dsnnml.training.joint_candidate_artifact import save_joint_candidate
from dsnnml.training.joint_candidate_identity import (
    FROZEN_NORMALIZATION,
    joint_inherited_evidence,
    validate_joint_candidate_data,
)
from dsnnml.training.joint_temporal import data_parameters
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.temporal_field_artifact import load_temporal_field_model


def _runtime(context):
    runtime, envelope = context.runtime, context.envelope
    value = runtime.metadata.get("joint_candidate") if runtime else None
    if (runtime is None or runtime.device != "cpu" or envelope is None
            or runtime.metadata.get("execution_shape") != "joint_temporal_v1"
            or "joint_training_id" in runtime.metadata
            or runtime.metadata.get("requested_delivery_format", "onnx") != "onnx"
            or not isinstance(value, dict) or set(value) != {"candidate_id", "recipe"}
            or not isinstance(value.get("candidate_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", value["candidate_id"])):
        raise ValueError("joint candidate requires owned CPU/ONNX runtime, recipe and candidate identity, without ordinary training identity")
    runtime.validate()
    envelope.validate()
    profile, spec = _profile(value["recipe"], candidate=True)
    node = profile.graph.nodes[0]
    original = value["recipe"]["nodes"][0]
    root = runtime.local_workspace()
    if (root.name != runtime.run_id or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", runtime.run_id)
            or context.component != "JointTemporalField" or envelope.component != context.component
            or context.node_id != node.node_id or envelope.node_id != node.node_id
            or context.stage_id != profile.stage_id("JointTemporalField") or envelope.stage_id != context.stage_id
            or envelope.graph_id != profile.graph.graph_id or context.parameters != original["parameters"]
            or set(context.inputs) != {"training_data"} or envelope.inputs != context.inputs
            or tuple(envelope.output_ports) != ("predictions",)
            or not re.fullmatch(r"[0-9a-f]{64}", context.execution_fingerprint)
            or envelope.execution_fingerprint != context.execution_fingerprint):
        raise ValueError("joint candidate runtime disagrees with its owned recipe/envelope")
    source_id = runtime.metadata.get("resume_source_run_id", "")
    if (not isinstance(source_id, str) or source_id and (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source_id)
            or source_id in {runtime.run_id, spec["parent_job_id"]})):
        raise ValueError("joint candidate retry source must differ from itself and its model parent")
    bound = {"candidate": value, "artifact": context.inputs["training_data"].to_dict(),
             "node_id": context.node_id, "stage_id": context.stage_id}
    binding = hashlib.sha256(json.dumps(bound, sort_keys=True, allow_nan=False,
        separators=(",", ":")).encode("utf-8")).hexdigest()
    return value, source_id, binding


def _load(store, root, owner, binding, check, *, batch_interval=0):
    """Bound file reads and verify the producer Run as well as numerical progress."""
    from dsnnml.inference.storage_scope import require_independent_path

    consumed = 0
    interrupted = []
    observed = set()

    def guard(path):
        require_independent_path(path)
        observed.add(path)

    def recheck():
        for path in observed:
            require_independent_path(path)

    guard(root)

    def consume(size):
        nonlocal consumed
        try:
            check("joint_candidate_checkpoint_read")
        except CancellationRequested as exc:
            interrupted.append(exc)
            raise
        consumed += size
        if consumed > MAX_SNAPSHOT_BYTES + 1:
            raise ValueError("joint candidate checkpoint exceeds byte budget")

    path, manifest, status = inspect_checkpoint(root, store.component, store.node_id,
        store.execution_fingerprint, consume=consume, read_guard=guard)
    if interrupted:
        raise interrupted[0]
    if path is None:
        if status == "manifest_not_found":
            stem, _ = checkpoint_identity(store.component, store.node_id, store.execution_fingerprint)
            guard(root)
            if any(root.glob(stem + "-*.pt")):
                raise ValueError("joint candidate checkpoint pointer missing beside orphan progress")
            recheck()
            return None
        raise ValueError("joint candidate checkpoint integrity failed: " + status)
    raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="CANDIDATE_PROGRESS_MISSING", read_guard=guard)
    if len(raw) != manifest["size_bytes"] or hashlib.sha256(raw).hexdigest() != manifest["sha256"]:
        raise ValueError("joint candidate checkpoint changed during reading")
    payload = decode_snapshot_bytes(raw)
    _, expected = checkpoint_identity(store.component, store.node_id, store.execution_fingerprint)
    keys = set(expected) | {"completed_epoch", "owner_run_id", "binding", "joint_candidate_state"}
    if batch_interval:
        keys.add("completed_batches")
    if (not isinstance(payload, dict) or set(payload) != keys
            or any(payload.get(key) != value for key, value in expected.items())
            or payload["owner_run_id"] != owner or payload["binding"] != binding
            or type(payload["completed_epoch"]) is not int or payload["completed_epoch"] < (0 if batch_interval else 1)
            or type(manifest.get("completed_epoch")) is not int
            or payload["completed_epoch"] != manifest["completed_epoch"]
            or not isinstance(payload["joint_candidate_state"], dict)
            or payload["joint_candidate_state"].get("completed_epoch") != payload["completed_epoch"]):
        raise ValueError("joint candidate checkpoint ownership, binding or epoch envelope mismatch")
    state = payload["joint_candidate_state"]
    if batch_interval:
        batches = payload["completed_batches"]
        if (type(batches) is not int or batches < 0
                or type(manifest.get("completed_batches")) is not int or manifest["completed_batches"] != batches
                or type(state.get("completed_batches")) is not int or state["completed_batches"] != batches
                or (payload["completed_epoch"] == 0 and batches == 0)
                or state.get("schema") != "joint-candidate-batch-v1"
                or type(state.get("checkpoint_interval_batches")) is not int
                or state["checkpoint_interval_batches"] != batch_interval):
            raise ValueError("joint candidate batch envelope mismatch")
    elif "completed_batches" in manifest:
        raise ValueError("joint epoch checkpoint cannot carry batch counts")
    recheck()
    return payload["joint_candidate_state"]


def _train(context, value, source_id, binding, prepared, data, check):
    runtime = context.runtime
    interval = prepared.budget.get("checkpoint_interval_batches", 0)
    # Conservative serialization estimate; not a hard RSS guarantee. Reject
    # before training a model whose dual-state/Adam progress could exceed reads.
    estimate = sum(t.numel() for t in prepared.fit.model.state_dict().values()) * 24 + 1024 * 1024
    if estimate > MAX_SNAPSHOT_BYTES:
        raise ValueError("joint candidate progress exceeds controlled serialization budget")
    root = runtime.local_workspace() / "checkpoints/in_progress"
    if root.resolve() != root.absolute():
        raise ValueError("joint candidate checkpoint directory cannot redirect")
    store = RunCheckpointStore(root, component=context.component, node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
        write_guard=require_independent_path)
    state = _load(store, root, runtime.run_id, binding, check, batch_interval=interval)
    used_source = runtime.run_id if state is not None else ""
    if state is None and source_id:
        source = runtime.sibling_workspace(source_id) / "checkpoints/in_progress"
        state = _load(store, source, source_id, binding, check, batch_interval=interval)
        if state is None:
            raise ValueError("joint candidate retry requires its direct source checkpoint")
        used_source = source_id
    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id,
            subject_id=context.envelope.graph_id, context={"stage_id": context.stage_id,
            "node_id": context.node_id, "component": context.component}, mode="a") as log:
        def persist(payload):
            check("joint_candidate_before_checkpoint")
            store.save({"joint_candidate_state": payload, "owner_run_id": runtime.run_id, "binding": binding},
                completed_epoch=payload["completed_epoch"],
                **({"completed_batches": payload["completed_batches"]} if interval else {}))

        def epoch(payload):
            persist(payload)
            log.epoch({**payload["history"][-1], "lr": prepared.budget["lr"]})

        result = fit_joint_candidate(prepared.fit, prepared.evidence, data, **prepared.budget,
            device=runtime.device, candidate_id=value["candidate_id"], resume=state,
            on_epoch=epoch, on_resume=persist, check=check, on_batch=persist if interval else None)
        resumed = result.resumed_from_epoch or result.resumed_from_batch
        log.run_end(best_epoch=result.best_epoch, best_val_loss=result.history[result.best_epoch - 1]["val_loss"],
            stopped_early=False, resumed_from_epoch=result.resumed_from_epoch,
            resumed_from_batch=result.resumed_from_batch, resume_source_job_id=used_source if resumed else "")
    return result, used_source if resumed else ""


def execute_joint_candidate(context):
    """Prepare, train/restore and deliver a service-owned CPU candidate node.

    Explicit retries without a valid complete epoch fail closed; they do not
    silently restart or search ancestors. Production node workers dispatch here;
    HTTP admission and JobManager retry registration are checked by the lifecycle.
    Runtime metadata must not be accepted from end users.
    """
    value, source_id, binding = _runtime(context)
    runtime = context.runtime

    def check(point):
        _cancel(context, point)

    check("joint_candidate_prepare")
    prepared = read_joint_parent(runtime.local_workspace(), value["recipe"],
        check=lambda: check("joint_candidate_parent"))
    with open_temporal_candidate_data(context.inputs["training_data"].to_dict(),
            data_parameters(context.parameters), check=check) as (_, data, fingerprint):
        actual = validate_joint_candidate_data(prepared.fit, prepared.evidence, data, prepared.budget["batch_size"],
            check=lambda: check("joint_candidate_data"))
        if actual != fingerprint:
            raise ValueError("joint candidate data fingerprint changed during preparation")
        result, used_source = _train(context, value, source_id, binding, prepared, data, check)
    # Recheck the pinned parent and source bytes before publishing, not after a
    # success card has been written. This is change detection, not an IO lock.
    current = read_joint_parent(runtime.local_workspace(), value["recipe"],
        check=lambda: check("joint_candidate_parent_recheck"))
    if current.identity != prepared.identity:
        raise ValueError("joint candidate parent changed during training")
    evidence = joint_inherited_evidence(prepared.fit, prepared.evidence, data)
    lineage = {**deepcopy(prepared.incremental), "parent_identity": prepared.identity,
        "parent_dataset_fingerprint": deepcopy(prepared.evidence["dataset_fingerprint"]),
        "candidate_dataset_fingerprint": fingerprint, "normalization_policy": FROZEN_NORMALIZATION,
        "pod_policy": "frozen_parent_basis_and_mean", "auto_publish": False}
    directory = _directory(context)
    native = directory / "joint-candidate.pt"
    check("joint_candidate_before_native_publish")
    digest = save_joint_candidate(result, prepared.fit, prepared.evidence, data, native,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint)
    fit = load_temporal_field_model(native, sha256=digest, node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint)
    assessment = None
    if "assessment" in prepared.incremental:
        from dsnnml.service.joint_candidate_assessment import assess_joint_candidate

        def assessment(candidate_model):
            return assess_joint_candidate(runtime.local_workspace(), value["recipe"], prepared,
                candidate_model, check=check)

    delivered = _deliver(context, data, fit, directory, evaluation_batch_size=prepared.budget["batch_size"],
        assessment_callback=assessment,
        candidate_details={"training_evidence": evidence, "lineage": lineage,
            "resumed_from_epoch": result.resumed_from_epoch, "resume_source_job_id": used_source,
            "resumed_from_batch": result.resumed_from_batch,
            "checkpoint_interval_batches": prepared.budget.get("checkpoint_interval_batches", 0)})
    delivered.artifacts["checkpoint"] = str(native)
    ref = delivered.output_artifacts.pop("reconstructed_field")
    delivered.output_artifacts["predictions"] = replace(ref,
        artifact_id=f"{runtime.run_id}:{context.node_id}:predictions",
        metadata={**ref.metadata, "execution_shape": "joint_temporal_v1", "candidate_id": value["candidate_id"],
            "incremental": lineage, "resumed_from_epoch": result.resumed_from_epoch, "resume_source_job_id": used_source,
            "resumed_from_batch": result.resumed_from_batch,
            "checkpoint_interval_batches": prepared.budget.get("checkpoint_interval_batches", 0)})
    return delivered
