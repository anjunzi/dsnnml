"""Two real node workers for the controlled CNN/LSTM graph.

Node orchestration shared by the controlled production JobContext adapter.
Terminal-state and download gates remain the responsibility of JobManager.
"""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactBindingSet, ArtifactRef, GraphArtifactFlow
from dsnnml.domain.cnn_temporal_graph import validate_cnn_temporal_graph
from dsnnml.domain.cnn_temporal_initialization import bind_fresh_order
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.cnn_temporal_delivery import (
    MANIFEST,
    _model_identity,
    inspect_cnn_temporal_delivery,
    run_cnn_temporal_delivery,
)
from dsnnml.service.cnn_temporal_publication import publish_cnn_temporal_delivery
from dsnnml.service.cnn_temporal_source import _hash
from dsnnml.service.cnn_temporal_stage import prepare_cnn_temporal_stage
from dsnnml.service.cnn_temporal_training import run_cnn_temporal_training
from dsnnml.service.compute_device import is_resolved_training_device
from dsnnml.service.dag_executor import StagedDagExecutor
from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRuntimeResources,
)
from dsnnml.service.stage_manifest import StageManifestStore

SHAPE = "cnn_temporal_v1"
RUNTIME = "cnn_temporal_runtime.json"


def _runtime_payload(run_id, recipe, artifact, resume_id, fresh_order_id=None, device="cpu"):
    """Bind fresh runs to an order, without changing runtime-policy snapshots.

    This internal identity is not public admission: callers must still verify
    the authoritative order and direct retry lineage before execution.
    """
    payload = {"contract": SHAPE, "run_id": run_id, "recipe_snapshot": recipe,
               "artifact": artifact.to_dict(), "resume_source_run_id": resume_id}
    if device != "cpu":
        payload["training_device"] = device
    return bind_fresh_order(payload, fresh_order_id)


def _runtime_snapshot(workspace, recipe, artifact, resume_id, fresh_order_id=None, device="cpu"):
    payload = _runtime_payload(workspace.name, recipe, artifact, resume_id, fresh_order_id, device)
    if resume_id is not None:
        runtime = NodeRuntimeResources.from_local_workspace(workspace.name, workspace)
        source = runtime.sibling_workspace(resume_id)
        saved = json.loads(_read_file(source / RUNTIME, 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING"))
        if not isinstance(saved, dict) or saved != {
                **payload, "run_id": resume_id, "resume_source_run_id": saved.get("resume_source_run_id")}:
            raise ValueError("CNN temporal retry source has a different immutable runtime contract")
    target = workspace / RUNTIME
    if not target.exists() and not target.is_symlink():
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(raw) > 1024 * 1024:
            raise ValueError("CNN temporal runtime snapshot exceeds 1 MiB")
        with tempfile.TemporaryDirectory(prefix=".cnn-temporal-runtime-", dir=workspace) as temporary:
            path = Path(temporary) / "snapshot.json"
            with path.open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(path, target)
            except FileExistsError:
                pass  # Compare the concurrently published immutable snapshot.
    if json.loads(_read_file(target, 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")) != payload:
        raise ValueError("CNN temporal Run recipe/data cannot be changed in place")


class _RevalidatedStages(StageManifestStore):
    def restore(self, context):
        # Never return a generic cached stage before checking source/data. The
        # handlers own strict local feature/epoch/committed-delivery reuse.
        return None


def _canonical_recipe(recipe):
    nodes = recipe.get("nodes", []) if isinstance(recipe, dict) else []
    cnn = [n for n in nodes if isinstance(n, dict) and n.get("component") == "CNNFieldEncoder"]
    if len(cnn) != 1 or not isinstance(cnn[0].get("parameters"), dict):
        raise ValueError("CNN temporal runtime requires one explicit CNN source")
    return validate_cnn_temporal_graph(recipe, source_job_id=cnn[0]["parameters"].get("source_job_id"))


def _feature_ref(workspace, node_id, stage):
    return ArtifactRef(artifact_id=f"{workspace.name}:{node_id}:features", uri=stage.artifact_path.as_uri(),
        kind="stage_output", format="npz", version="1.0", checksum="sha256:" + stage.artifact_sha256,
        metadata={"contract": "cnn-temporal-feature-stage-v1", "stage_identity": stage.descriptor["stage_identity"]})


def execute_cnn_temporal_node(context):
    """Worker handler; metadata is built by the service, not an HTTP override."""
    runtime = context.runtime
    if runtime is None or runtime.metadata.get("execution_shape") != SHAPE:
        raise ValueError("CNN temporal nodes require a pinned runtime")
    metadata = runtime.metadata
    device = metadata.get("training_device", "cpu")
    if not is_resolved_training_device(device) or runtime.device != (
            device if context.component == "LSTMBlackbox" else "cpu"):
        raise ValueError("CNN temporal nodes require CPU features and the pinned LSTM device")
    if metadata.get("requested_delivery_format", "onnx") != "onnx":
        raise ValueError("CNN temporal nodes only deliver ONNX")
    recipe = _canonical_recipe(metadata.get("recipe_snapshot"))
    graph = ModelGraph.from_dict(recipe)
    plan = ExecutionPlanner.build(graph)
    node = next((n for n in graph.nodes if n.node_id == context.node_id), None)
    if node is None:
        raise ValueError("CNN temporal node is absent from recipe")
    envelope = context.envelope
    if envelope is None or (envelope.graph_id, envelope.component, envelope.parameters, envelope.input_ports, envelope.output_ports) != (
            graph.graph_id, node.component, node.parameters, node.input_ports, node.output_ports):
        raise ValueError("CNN temporal envelope and immutable recipe differ")
    expected_stage = next(s.stage_id for s in plan.stages if node.node_id in s.node_ids)
    if context.stage_id != expected_stage:
        raise ValueError("CNN temporal stage identity differs from recipe")
    workspace = runtime.local_workspace()
    if workspace.name != runtime.run_id:
        raise ValueError("CNN temporal runtime and workspace identity differ")
    source = recipe["nodes"][0]["parameters"]
    parent = runtime.sibling_workspace(source["source_job_id"])
    artifact = ArtifactRef.from_value(metadata["source_artifact"])
    pinned_runtime = json.loads(_read_file(workspace / RUNTIME, 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING"))
    fresh_order_id = metadata.get("fresh_order_id")
    if pinned_runtime != _runtime_payload(workspace.name, recipe, artifact,
                                          metadata.get("resume_source_run_id"), fresh_order_id, device):
        raise ValueError("CNN temporal worker request differs from the pinned runtime")
    options = recipe["metadata"]["cnn_temporal_execution"]
    kwargs = dict(parent=parent, workspace=workspace, artifact=artifact.to_dict(),
        parameters=recipe["metadata"]["cnn_temporal_data"], expected_source_identity=source["expected_source_identity"],
        extraction_batch_size=options["extraction_batch_size"], cancellation_token=context.cancellation_token)
    if node.component == "CNNFieldEncoder":
        if set(context.inputs) != {"training_data"} or context.inputs["training_data"].to_dict() != artifact.to_dict():
            raise ValueError("CNN temporal source artifact differs from node binding")
        stage = prepare_cnn_temporal_stage(**kwargs)
        ref = _feature_ref(workspace, node.node_id, stage)
        return NodeExecutionResult(artifacts={"features": str(stage.artifact_path)}, output_artifacts={"features": ref},
            outputs={"summary": {"stage_identity": stage.descriptor["stage_identity"], "feature_stage_reused": stage.reused,
                                  "source_identity": source["expected_source_identity"]}})
    if node.component != "LSTMBlackbox" or set(context.inputs) != {"features"}:
        raise ValueError("CNN temporal LSTM requires exactly the upstream features artifact")
    feature = context.inputs["features"]
    # Only the explicitly bound local upstream artifact is accepted; never copy
    # an arbitrary external feature file over the canonical owned stage.
    if (feature.uri != (workspace / "cnn_temporal_features.npz").as_uri()
            or not feature.checksum.startswith("sha256:")):
        raise ValueError("CNN temporal LSTM feature path or checksum is invalid")
    kwargs["expected_artifact_sha256"] = feature.checksum[7:]
    stage = prepare_cnn_temporal_stage(**kwargs)
    if feature.to_dict() != _feature_ref(workspace, recipe["nodes"][0]["node_id"], stage).to_dict():
        raise ValueError("CNN temporal upstream artifact identity differs")
    kwargs["training"] = node.parameters
    kwargs["device"] = device
    kwargs["fresh_order_id"] = fresh_order_id
    kwargs["event_context"] = {"stage_id": context.stage_id, "node_id": context.node_id,
                               "component": context.component}
    resume_id = metadata.get("resume_source_run_id")
    if resume_id:
        runtime.sibling_workspace(resume_id)
        local_checkpoint = workspace / "cnn_temporal_training"
        # Lineage is immutable above. Once this Run has a checkpoint, retry its
        # own strict state; corruption must fail, never fall back to the parent.
        if not local_checkpoint.exists() or not any(local_checkpoint.iterdir()):
            kwargs["resume_from_run"] = resume_id
    commit = workspace / MANIFEST
    reused = commit.exists() or commit.is_symlink()
    if reused:
        # Strict epoch validation re-establishes the selected model identity.
        # A commit alone must never bypass source/data/weight verification.
        fit = run_cnn_temporal_training(**kwargs, require_completed=True).fit
        identity = _model_identity(fit.model, fit.context, fit.best_epoch)
    else:
        order = metadata.get("production_order")
        if order is not None and (_canonical_recipe(order["recipe_snapshot"]) != recipe
                or order.get("order_id") != fresh_order_id
                or ArtifactRef.from_value(order["data_bindings"][recipe["nodes"][0]["node_id"] + ".training_data"]).to_dict() != artifact.to_dict()):
            raise ValueError("CNN temporal original metadata order differs from worker request")
        manifest = run_cnn_temporal_delivery(**kwargs, evaluation_batch_size=options["evaluation_batch_size"],
                                             inference_order=order)
        identity = manifest["model_identity"]
    paths = inspect_cnn_temporal_delivery(workspace, expected_model_identity=identity)
    report = json.loads(paths["report.json"].read_text(encoding="utf-8"))
    if report["training"]["device"] != device or report["evaluation"]["batch_size"] != options["evaluation_batch_size"]:
        raise ValueError("committed CNN temporal evaluation configuration differs")
    registered = publish_cnn_temporal_delivery(workspace, expected_model_identity=identity,
        cancellation_token=context.cancellation_token)
    prediction = ArtifactRef.from_local_file(f"{workspace.name}:{node.node_id}:predictions", registered["model"],
        kind="model", format="onnx", metadata={"model_identity": identity, "execution_shape": SHAPE})
    from dsnnml.training.evaluation_contract import internal_metric_summary

    metrics = internal_metric_summary(report["evaluation"])
    summary = {**metrics, "best_epoch": report["training"]["best_epoch"],
        **{key: report["training"][key] for key in ("resumed_from_epoch", "resumed_from_batch",
                                                  "resume_source_job_id", "checkpoint_interval_batches")},
        "sample_count": report["evaluation"]["sample_count"], "model_identity": identity,
        "delivery_reused": reused, "onnx_step_model": str(registered["model"]), "production_ready": False}
    outputs = {"summary": summary}
    if not reused:
        from dsnnml.service.cnn_temporal_inference_metadata import write_cnn_temporal_metadata

        receipt = write_cnn_temporal_metadata(context, model_path=registered["model"])
        if receipt is not None:
            outputs["inference_metadata"] = receipt
    return NodeExecutionResult(metrics=metrics, outputs=outputs,
        output_artifacts={"predictions": prediction}, artifacts={**{k: str(v) for k, v in registered.items()},
        "delivery_manifest": str(commit)})


def run_cnn_temporal_graph(workspace, recipe, artifact, *, resume_source_run_id=None, cancellation_token=None, backend=None,
                           fresh_order_id=None, ordinary_launch_token=None, production_order=None, device="cpu"):
    """Internal supervised two-node execution, without job/order registration.

    Caller serializes access to this owned Run. No global stage restoration or
    automatic source search; an explicitly requested missing checkpoint fails.
    The optional launch token comes only from the service-owned JobContext.
    Direct SDK execution does not create or backfill recovery authority.
    """
    from dsnnml.service.runner import build_production_node_runner_registry

    workspace = Path(workspace).absolute()
    if not workspace.is_dir() or workspace.resolve() != workspace:
        raise ValueError("CNN temporal graph requires an existing owned Run workspace")
    canonical = _canonical_recipe(recipe)
    graph = ModelGraph.from_dict(canonical)
    plan = ExecutionPlanner.build(graph)
    ref = ArtifactRef.from_value(artifact)
    if not is_resolved_training_device(device) or (
            device != "cpu" and canonical["nodes"][1]["parameters"].get("checkpoint_interval_batches")):
        raise ValueError("CNN temporal requires a resolved device and CPU-only batch checkpoints")
    _runtime_snapshot(workspace, canonical, ref, resume_source_run_id, fresh_order_id, device)
    bindings = ArtifactBindingSet.from_raw(graph, {canonical["nodes"][0]["node_id"] + ".training_data": ref.to_dict()})
    flow = GraphArtifactFlow(graph, bindings)
    observer = _RevalidatedStages(workspace / "stages")
    backend = backend or NodeProcessExecutionBackend(build_production_node_runner_registry)
    implementation = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    metadata = {"execution_shape": SHAPE, "recipe_snapshot": canonical, "source_artifact": ref.to_dict(),
                "training_device": device,
                "resume_source_run_id": resume_source_run_id, "executor": backend.kind.value}
    if fresh_order_id is not None:
        metadata["fresh_order_id"] = fresh_order_id
    if ordinary_launch_token is not None:
        metadata["ordinary_launch_token"] = ordinary_launch_token

    def check(point):
        if cancellation_token is not None:
            cancellation_token.raise_if_requested(point)

    def execute(node, completed):
        if ordinary_launch_token is not None and backend.kind.value != "node_process":
            from dsnnml.service import ordinary_process_authority
            ordinary_process_authority.untracked(ordinary_launch_token)
        inputs = flow.inputs_for_node(node.node_id)
        fingerprint = _hash(bind_fresh_order({"contract": SHAPE, "implementation": implementation, "recipe": canonical,
            "training_device": device,
            "node_id": node.node_id, "inputs": {k: v.fingerprint_dict() for k, v in inputs.items()}}, fresh_order_id))
        envelope = NodeExecutionEnvelope.from_plan(graph, plan, node.node_id, inputs=inputs, execution_fingerprint=fingerprint)
        request = NodeExecutionRequest(request_id=f"{workspace.name}:{envelope.stage_id}:{node.node_id}",
            envelope=envelope,
            runtime=NodeRuntimeResources.from_local_workspace(workspace.name, workspace,
                device=device if node.component == "LSTMBlackbox" else "cpu", metadata={
                **metadata, **({"production_order": production_order}
                              if node.component == "LSTMBlackbox" and production_order is not None else {})}))
        result = backend.execute(request, observer=observer, cancellation_token=cancellation_token)
        flow.publish(node.node_id, result.output_artifacts)
        return result

    check("cnn_temporal_graph_start")
    return StagedDagExecutor(graph, plan).execute(execute, check_cancellation=check)
