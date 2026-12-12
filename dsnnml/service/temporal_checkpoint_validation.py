"""Bounded ordinary temporal progress inspection, without training or writes.

The numerical entry is for an isolated CPU worker. It is not a stopped-Run
grant and must not be used to deserialize arbitrary externally uploaded models.
"""

import hashlib
import re

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.temporal_geometry import MAX_TEMPORAL_BYTES
from dsnnml.domain.temporal_graph import NETWORK_PARAMETERS, SHAPE
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.s3_temporal_pod_recovery import _canonical
from dsnnml.service.temporal_checkpoint_provenance import _checked_bytes as _bytes
from dsnnml.service.temporal_checkpoint_provenance import _checked_checkpoint

CONTRACT = "temporal-ordinary-checkpoint-inspection-v1"


def _worker_context(body):
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionRequest

    if type(body) is not dict or set(body) != {"request", "manifest_sha256"}:
        raise ValueError("temporal inspection request fields differ")
    request = NodeExecutionRequest.from_dict(body["request"])
    if _canonical(request.to_dict()) != _canonical(body["request"]):
        raise ValueError("temporal inspection request is not canonical")
    envelope = request.envelope
    return NodeExecutionContext(component=envelope.component, node_id=envelope.node_id, stage_id=envelope.stage_id,
        inputs=envelope.inputs, execution_fingerprint=envelope.execution_fingerprint, envelope=envelope, runtime=request.runtime)


def inspect_worker_body(body):
    context = _worker_context(body)
    report = inspect_temporal_checkpoint(context)
    if report["manifest_sha256"] != body["manifest_sha256"]:
        raise ValueError("temporal checkpoint changed after inspection was requested")
    return {**report, "request_sha256": hashlib.sha256(_canonical(body).encode()).hexdigest()}


def verify_worker_report(body, report):
    """Parent-side byte and identity recheck; never reconstruct a model here."""
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.checkpoint_integrity import (
        MANIFEST_LIMIT,
        checkpoint_identity,
    )
    from dsnnml.service.s3_temporal_pod_recovery import read_temporal_artifact
    from dsnnml.service.temporal_checkpoint_provenance import require_committed_files
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    context = _worker_context(body)
    runtime = context.runtime
    keys = {"contract", "recovery_authorized", "run_id", "training_id", "node_id", "execution_fingerprint",
            "manifest_sha256", "checkpoint_sha256", "checkpoint_file", "source_identity", "basis_identity",
            "completed_epoch", "completed_batches", "request_sha256"}
    if (type(report) is not dict or set(report) != keys or report["contract"] != CONTRACT
            or report["recovery_authorized"] is not False
            or report["request_sha256"] != hashlib.sha256(_canonical(body).encode()).hexdigest()
            or report["manifest_sha256"] != body["manifest_sha256"]
            or report["run_id"] != runtime.run_id or report["training_id"] != runtime.metadata.get("temporal_training_id")
            or report["node_id"] != context.node_id or report["execution_fingerprint"] != context.execution_fingerprint
            or any(type(report[key]) is not int or report[key] < 0 for key in ("completed_epoch", "completed_batches"))):
        raise ValueError("temporal checkpoint worker report identity invalid")
    root = runtime.local_workspace() / "checkpoints/in_progress"
    stem, _ = checkpoint_identity(context.component, context.node_id, context.execution_fingerprint)
    if hashlib.sha256(_bytes(root / f"{stem}-resume.json", MANIFEST_LIMIT)).hexdigest() != body["manifest_sha256"]:
        raise ValueError("temporal checkpoint manifest changed after worker")
    consumed = 0

    def consume(amount):
        nonlocal consumed
        consumed += amount
        if consumed > MAX_ARTIFACT_BYTES + 1:
            raise ValueError("temporal parent checkpoint check exceeds budget")

    path, manifest, _ = _checked_checkpoint(context, root, consume)
    if (path is None or path.name != report["checkpoint_file"] or manifest["sha256"] != report["checkpoint_sha256"]
            or manifest["completed_epoch"] != report["completed_epoch"]
            or manifest.get("completed_batches", 0) != report["completed_batches"]):
        raise ValueError("temporal checkpoint changed after worker")
    upstream = context.inputs["coefficients"]
    if any(report[key] != upstream.metadata.get(key) for key in ("source_identity", "basis_identity")):
        raise ValueError("temporal worker projection identity differs")
    read_temporal_artifact(ArtifactRef.from_value(runtime.metadata["source_artifact"]), MAX_TEMPORAL_BYTES)
    read_temporal_artifact(upstream, MAX_ARTIFACT_BYTES)
    consumed = 0
    final_path, final_manifest, _ = _checked_checkpoint(context, root, consume)
    require_committed_files(root, stem, {f"{stem}-resume.json", path.name}, lambda _: None,
                            read_guard=require_independent_path)
    if (final_path != path or final_manifest != manifest
            or hashlib.sha256(_bytes(root / f"{stem}-resume.json", MANIFEST_LIMIT)).hexdigest() != body["manifest_sha256"]):
        raise ValueError("temporal checkpoint changed during final parent check")
    return report


def inspection_body(context):
    from dataclasses import replace

    from dsnnml.service.checkpoint_integrity import MANIFEST_LIMIT, checkpoint_identity
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.temporal_checkpoint_provenance import _checked_bytes
    from dsnnml.service.temporal_field_execution import _cancel

    _cancel(context, "before_temporal_checkpoint_inspection")
    stem, _ = checkpoint_identity(context.component, context.node_id, context.execution_fingerprint)
    manifest = context.runtime.local_workspace() / "checkpoints/in_progress" / f"{stem}-resume.json"
    metadata = {key: value for key, value in context.runtime.metadata.items() if key in {
        "s3_strict_resume", "execution_shape", "source_artifact", "data_parameters", "component_definitions",
        "temporal_training_id", "s3_temporal_checkpoint_claim", "s3_temporal_pretraining_claim"}}
    request = NodeExecutionRequest(request_id="temporal-checkpoint-inspection", envelope=context.envelope,
        runtime=replace(context.runtime, metadata=metadata))
    return {"request": request.to_dict(), "manifest_sha256": hashlib.sha256(_checked_bytes(manifest, MANIFEST_LIMIT)).hexdigest()}


def inspect_temporal_checkpoint_isolated(context):
    from dsnnml.service.pod_projection_worker import verify_temporal_checkpoint_isolated
    from dsnnml.service.temporal_field_execution import _cancel

    body = inspection_body(context)
    report = verify_temporal_checkpoint_isolated(body)
    _cancel(context, "after_temporal_checkpoint_inspection")
    return report


def _parameters(context):
    parameters = dict(context.parameters)
    definitions = context.runtime.metadata.get("component_definitions", {})
    if definitions:
        definition = definitions.get("LSTMBlackbox")
        if (parameters.get("component_definition") != definition or not isinstance(definition, dict)
                or set(parameters) - {"component_definition", "epochs", "batch_size", "lr", "seed", "checkpoint_interval_batches"}):
            raise ValueError("temporal checkpoint definition differs from original node")
        parameters.pop("component_definition")
        parameters.update({key: definition["architecture"][key] for key in ("hidden_dims", "dropout")})
    if set(parameters) - NETWORK_PARAMETERS:
        raise ValueError("temporal checkpoint contains unsupported parameters")
    values = dict(hidden_dims=[16], epochs=4, batch_size=8, lr=.001, seed=42, dropout=0., checkpoint_interval_batches=0)
    values.update(parameters)
    from dsnnml.training.temporal_field_training import _validate_training

    _validate_training(**{key: values[key] for key in values if key != "checkpoint_interval_batches"}, device="cpu")
    interval = values["checkpoint_interval_batches"]
    if values["epochs"] > 256 or values["batch_size"] > 1024 or type(interval) is not int or interval < 0:
        raise ValueError("temporal checkpoint ordinary budget invalid")
    return values


def inspect_temporal_checkpoint(context):
    import torch

    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.models.temporal_field import TemporalFieldPredictor
    from dsnnml.service.checkpoint_integrity import (
        MANIFEST_LIMIT,
        checkpoint_identity,
    )
    from dsnnml.service.s3_temporal_pod_recovery import read_temporal_artifact
    from dsnnml.service.temporal_checkpoint_provenance import require_committed_files
    from dsnnml.service.temporal_field_execution import _cancel, _data, _upstream
    from dsnnml.training.temporal_candidate_resume import validate_resume
    from dsnnml.training.temporal_field_artifact import (
        MAX_ARTIFACT_BYTES,
        MAX_MODEL_ELEMENTS,
        _load_payload,
        load_temporal_projection,
    )

    runtime = context.runtime
    if (runtime is None or context.envelope is None or context.component != "LSTMBlackbox"
            or set(context.inputs) != {"coefficients"} or str(runtime.device) != "cpu"
            or runtime.metadata.get("execution_shape") != SHAPE or runtime.metadata.get("s3_strict_resume") is not True):
        raise ValueError("temporal checkpoint inspection requires strict ordinary CPU context")
    training_id = runtime.metadata.get("temporal_training_id")
    if type(training_id) is not str or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", training_id) is None:
        raise ValueError("temporal checkpoint requires immutable training identity")
    workspace = runtime.local_workspace()
    if workspace.resolve() != workspace.absolute() or workspace.is_symlink() or workspace.name != runtime.run_id:
        raise ValueError("temporal checkpoint workspace identity differs")
    parameters = _parameters(context)
    interval = parameters["checkpoint_interval_batches"]
    progress = workspace / "checkpoints/in_progress"
    stem, expected = checkpoint_identity(context.component, context.node_id, context.execution_fingerprint)
    manifest_path = progress / f"{stem}-resume.json"
    before = _bytes(manifest_path, MANIFEST_LIMIT)
    consumed = 0

    def consume(amount):
        nonlocal consumed
        consumed += amount
        _cancel(context, "temporal_checkpoint_inspection_read")
        if consumed > MAX_ARTIFACT_BYTES + 1:
            raise ValueError("temporal checkpoint exceeds bounded file size")

    path, manifest, status = _checked_checkpoint(context, progress, consume)
    if path is None:
        raise ValueError("temporal checkpoint files failed inspection: " + status)
    require_committed_files(progress, stem, {manifest_path.name, path.name}, lambda point: _cancel(context, point),
                            read_guard=require_independent_path)
    manifest_keys = set(expected) | {"completed_epoch", "checkpoint_file", "size_bytes", "sha256"}
    if interval:
        manifest_keys.add("completed_batches")
    if set(manifest) != manifest_keys:
        raise ValueError("temporal checkpoint manifest fields differ from progress mode")
    require_independent_path(path)
    try:
        payload = _load_payload(path, manifest["sha256"])
    finally:
        require_independent_path(path)
    keys = set(expected) | {"ordinary_state", "s3_temporal_checkpoint", "completed_epoch"}
    if interval:
        keys.add("completed_batches")
    from dsnnml.service.temporal_ordinary_training import _strict_identity

    expected_identity = _strict_identity(runtime.run_id, training_id, runtime.metadata.get("s3_temporal_checkpoint_claim"),
                                        runtime.metadata.get("s3_temporal_pretraining_claim"))
    if (type(payload) is not dict or set(payload) != keys
            or any(_canonical(payload[key]) != _canonical(value) for key, value in expected.items())
            or _canonical(payload["s3_temporal_checkpoint"]) != _canonical(expected_identity)
            or type(payload["ordinary_state"]) is not dict):
        raise ValueError("temporal checkpoint payload identity differs")
    state = payload["ordinary_state"]
    for key in ("completed_epoch", "completed_batches") if interval else ("completed_epoch",):
        if (type(payload[key]) is not int or payload[key] < 0
                or type(manifest.get(key)) is not int or type(state.get(key)) is not int
                or payload[key] != manifest[key] or payload[key] != state[key]):
            raise ValueError("temporal checkpoint progress envelope differs")
    source = ArtifactRef.from_value(runtime.metadata.get("source_artifact"))
    read_temporal_artifact(source, MAX_TEMPORAL_BYTES)
    data = _data(context)
    upstream, projection_path = _upstream(context, "coefficients")
    require_independent_path(projection_path)
    try:
        projection = load_temporal_projection(projection_path, data, sha256=upstream.checksum.split(":")[-1],
            node_id=upstream.metadata.get("node_id"), execution_fingerprint=upstream.metadata.get("execution_fingerprint"))
    finally:
        require_independent_path(projection_path)
    if (upstream.metadata.get("source_identity") != projection.source_identity
            or upstream.metadata.get("basis_identity") != projection.basis_identity
            or getattr(projection.pod, "component_definition", None) != runtime.metadata.get("component_definitions", {}).get("PODReducer")):
        raise ValueError("temporal checkpoint upstream projection identity differs")
    rows, dimension = data.flat_fields.shape
    rank = projection.pod.config.n_modes
    train = data.plans["train"]
    widths = [rank, *parameters["hidden_dims"]]
    elements = sum(4 * b * (a + b + 2) for a, b in zip(widths, widths[1:])) + widths[-1] * rank + rank
    if (elements + dimension * rank + dimension + 5 * rank > MAX_MODEL_ELEMENTS
            or rows * dimension * rank > 64_000_000 or parameters["epochs"] * len(train) > 8_000_000):
        raise ValueError("temporal checkpoint numerical verification budget exceeded")
    # Exact original normalization arithmetic, but no fit, forward/backward,
    # optimizer step, state installation or persistence callback.
    with torch.no_grad():
        coefficients = projection.pod.encode(torch.tensor(data.flat_fields, dtype=torch.float32))
        fitted = coefficients[train.start:train.stop].double()
        mean, scale = fitted.mean(dim=0).float(), fitted.std(dim=0, unbiased=False).float()
        scale = torch.where(scale < 1e-6, torch.ones_like(scale), scale)
    if not torch.isfinite(coefficients).all() or not torch.isfinite(scale).all():
        raise ValueError("temporal checkpoint source normalization nonfinite")
    with torch.random.fork_rng(devices=[]):
        model = TemporalFieldPredictor(projection.pod, sequence_length=train.sequence_length,
            hidden_dims=parameters["hidden_dims"], coefficient_mean=mean.tolist(), coefficient_scale=scale.tolist(),
            dropout=parameters["dropout"])
        optimizer = torch.optim.Adam(model.network.parameters(), lr=parameters["lr"])
        expected_context = {"training_id": training_id, "source_identity": projection.source_identity,
            "basis_identity": projection.basis_identity, "pod_report": projection.report,
            "pod_definition": getattr(projection.pod, "component_definition", None),
            "architecture": vars(model.network.config), "device": "cpu",
            "budget": {key: parameters[key] for key in ("epochs", "batch_size", "lr", "seed")}}
        try:
            validate_resume(state, model, optimizer, expected_context, len(train), torch.device("cpu"),
                check=lambda point: _cancel(context, point), expected_schema="temporal-ordinary-epoch-v1", batch_interval=interval)
        except CancellationRequested:
            raise
        except RuntimeError as exc:
            raise ValueError("temporal checkpoint numerical or random state invalid") from exc
    # Final independent byte checks, not just a report copied from the payload.
    consumed = 0
    final_path, final_manifest, _ = _checked_checkpoint(context, progress, consume)
    if final_path != path or final_manifest != manifest or _bytes(manifest_path, MANIFEST_LIMIT) != before:
        raise ValueError("temporal checkpoint changed during semantic inspection")
    read_temporal_artifact(source, MAX_TEMPORAL_BYTES)
    read_temporal_artifact(upstream, MAX_ARTIFACT_BYTES)
    require_committed_files(progress, stem, {manifest_path.name, path.name}, lambda point: _cancel(context, point),
                            read_guard=require_independent_path)
    if _bytes(manifest_path, MANIFEST_LIMIT) != before:
        raise ValueError("temporal checkpoint manifest changed during final directory check")
    return {"contract": CONTRACT, "recovery_authorized": False, "run_id": runtime.run_id,
        "training_id": training_id, "node_id": context.node_id, "execution_fingerprint": context.execution_fingerprint,
        "manifest_sha256": hashlib.sha256(before).hexdigest(), "checkpoint_sha256": manifest["sha256"],
        "checkpoint_file": path.name, "source_identity": projection.source_identity, "basis_identity": projection.basis_identity,
        "completed_epoch": state["completed_epoch"], "completed_batches": state.get("completed_batches", 0)}
