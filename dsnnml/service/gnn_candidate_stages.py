"""Internal fixed-POD candidate node handlers; public routes are gated elsewhere."""

import copy
import hashlib
import json
import os
import re
import uuid
from dataclasses import replace

import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.gnn_incremental import field_candidate_nodes, field_candidate_physics
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.models.gnn_topology import GNNTopologyModel
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.gnn_candidate_runtime import open_prepared_gnn_candidate
from dsnnml.service.gnn_incremental import gnn_candidate_lineage, load_gnn_parent
from dsnnml.service.gnn_snapshot import save_gnn_snapshot, validate_gnn_pod, validate_gnn_snapshot
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.parent_snapshot import MAX_SNAPSHOT_BYTES, decode_snapshot_bytes
from dsnnml.training.gnn_candidate import fit_gnn_candidate
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def _check(context, point):
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(point)


def _candidate(context):
    if context.runtime is None:
        raise ValueError("GNN candidate node requires runtime resources")
    value = context.runtime.metadata.get("gnn_candidate")
    if (not isinstance(value, dict) or set(value) != {"candidate_id", "recipe"}
            or not isinstance(value.get("candidate_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value["candidate_id"])):
        raise ValueError("GNN candidate node requires owned candidate identity and recipe")
    nodes = field_candidate_nodes(ModelGraph.from_dict(value["recipe"]))
    node = next((node for node in nodes if node.component == context.component), None)
    if node is None or node.node_id != context.node_id or node.parameters != context.parameters:
        raise ValueError("GNN candidate runtime recipe does not match node")
    return value


def _save(path, payload, context):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        _check(context, "gnn_candidate_stage_publish")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _result(context, path, payload, port, version, *, native=None):
    reference = ArtifactRef.from_local_file(f"{context.envelope.graph_id}:{context.node_id}:{port}", path,
                                            kind="stage_output", format="application/x-pytorch", version=version,
                                            metadata={"component": context.component, "node_id": context.node_id, "port": port})
    descriptor = {"schema_version": "1.0", "component": context.component,
                  "execution_fingerprint": context.execution_fingerprint, "checkpoint_sha256": reference.checksum[7:],
                  "candidate_id": payload["candidate_id"], "incremental": copy.deepcopy(payload["incremental"])}
    if native is None:
        descriptor["fit_report"] = copy.deepcopy(payload["fit_report"])
        metrics = {"energy_captured": payload["fit_report"]["energy_captured"], "n_modes": payload["config"]["n_modes"]}
    else:
        descriptor.update({key: copy.deepcopy(payload[key]) for key in ("dataset_fingerprint", "best_epoch", "best_val_loss",
                          "history", "coeff_mse_reduction", "resumed_from_epoch", "resume_status", "resume_source_job_id")})
        descriptor["native_snapshot_schema"] = "1.0"
        if "checkpoint_interval_batches" in payload:
            descriptor.update({key: payload[key] for key in ("checkpoint_interval_batches", "resumed_from_batch")})
        metrics = {"best_epoch": payload["best_epoch"], "best_val_loss": payload["best_val_loss"]}
    artifacts = {"checkpoint": str(path)}
    if native is not None:
        artifacts["native_snapshot"] = str(native)
    return NodeExecutionResult(metrics=metrics, artifacts=artifacts, output_artifacts={port: reference}, outputs={"stage_state": descriptor})


def execute_candidate_pod(context):
    value = _candidate(context)
    if context.component != "PODReducer" or set(context.inputs) != {"snapshots"}:
        raise ValueError("candidate POD requires its snapshots input")
    root = context.runtime.local_workspace()
    with open_prepared_gnn_candidate(root, value["recipe"], context.inputs["snapshots"].to_dict(),
                                     check=lambda point: _check(context, point)) as (parameters, _, parent, identity):
        pod = copy.deepcopy(parent["pod"])
        payload = {**pod, "schema_version": "1.0", "component": "PODReducer", "node_id": context.node_id,
                   "candidate_id": value["candidate_id"], "dataset_fingerprint": identity,
                   "incremental": {**copy.deepcopy(parameters["incremental"]), "pod_policy": "frozen_parent_basis_and_mean"}}
        path = context.runtime.workspace_path(f"checkpoints/{context.node_id}-pod.pt")
        _save(path, payload, context)
    return _result(context, path, payload, "coefficients", "1.0")


def execute_candidate_gnn(context):
    value = _candidate(context)
    if context.component != "GNNTopologyModel" or set(context.inputs) != {"coefficients", "conditions"}:
        raise ValueError("candidate GNN requires coefficients and conditions")
    runtime, root = context.runtime, context.runtime.local_workspace()
    with open_prepared_gnn_candidate(root, value["recipe"], context.inputs["conditions"].to_dict(),
                                     check=lambda point: _check(context, point)) as (parameters, data, parent, identity):
        ref = context.inputs["coefficients"]
        path = ref.local_path(verify_checksum=False)
        if path is None or ref.kind != "stage_output" or ref.format != "application/x-pytorch" or ref.version != "1.0":
            raise ValueError("candidate GNN requires a native POD stage output")
        path.absolute().relative_to(root)
        raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING")
        if ref.checksum != "sha256:" + hashlib.sha256(raw).hexdigest():
            raise ValueError("candidate POD stage checksum mismatch")
        upstream = decode_snapshot_bytes(raw)
        graph = ModelGraph.from_dict(value["recipe"])
        pod_node, _, _ = field_candidate_nodes(graph)
        physics = field_candidate_physics(graph)
        expected_parent = {**parameters["incremental"], "pod_policy": "frozen_parent_basis_and_mean"}
        if (not isinstance(upstream, dict) or upstream.get("schema_version") != "1.0" or upstream.get("component") != "PODReducer"
                or upstream.get("node_id") != pod_node.node_id or upstream.get("incremental") != expected_parent
                or upstream.get("candidate_id") != value["candidate_id"] or upstream.get("dataset_fingerprint") != identity):
            raise ValueError("candidate POD stage identity mismatch")
        pod = {key: upstream.get(key) for key in ("config", "state_dict", "fit_report")}
        if "component_definition" in upstream:
            pod["component_definition"] = upstream["component_definition"]
        from dsnnml.domain.pod_identity import validate_pod_identity

        validate_pod_identity(pod, expected_definition=parent["pod"].get("component_definition"))
        validate_gnn_pod(pod, parent["pod"]["config"], inference_state=parent["state_dict"], check=lambda: _check(context, "gnn_candidate_pod"))
        if (json.dumps(pod["fit_report"], sort_keys=True) != json.dumps(parent["pod"]["fit_report"], sort_keys=True)
                or not torch.equal(pod["state_dict"]["explained_var"], parent["pod"]["state_dict"]["explained_var"])):
            raise ValueError("candidate POD report does not belong to parent")
        with torch.random.fork_rng(devices=[]):
            from dsnnml.models.gnn_designed import gnn_config_from_snapshot

            if "component_definition" in parameters and torch.device(runtime.device).type != "cpu":
                raise ValueError("custom GNN first version requires CPU")
            model = GNNTopologyModel(gnn_config_from_snapshot(parent["config"])).to(runtime.device)
        pod_payload, lineage = load_gnn_parent(root, parameters["incremental"], model, identity,
                                               physics=physics,
                                               check=lambda: _check(context, "gnn_candidate_parent_tensor"))
        store = RunCheckpointStore(runtime.workspace_path("checkpoints/in_progress"), component=context.component,
                                   node_id=context.node_id, execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
                                   write_guard=require_independent_path, read_guard=require_independent_path)
        saved, status = store.load(store.root)
        interval = parameters["checkpoint_interval_batches"]
        if interval and saved is None and (store.manifest_path.exists() or store.manifest_path.is_symlink()):
            raise ValueError("candidate local checkpoint failed integrity validation: " + status)
        source_id = runtime.metadata.get("resume_source_run_id") or ""
        used_source = runtime.run_id if saved is not None else ""
        if saved is None and status != "manifest_not_found":
            raise ValueError("candidate local checkpoint failed integrity validation: " + status)
        if saved is None and source_id:
            source = runtime.sibling_workspace(source_id)
            source_progress = source / "checkpoints/in_progress"
            saved, status = store.load(source_progress)
            if (status == "source_missing" and not source_progress.exists()
                    and not source_progress.is_symlink() and source_progress.resolve() == source_progress.absolute()):
                status = "manifest_not_found"
            if saved is None and (interval or status != "manifest_not_found"):
                raise ValueError("candidate source checkpoint failed integrity validation: " + status)
            used_source = source_id if saved is not None else ""
        if saved is not None and (not isinstance(saved.get("candidate_state"), dict)
                                  or saved.get("completed_epoch") != saved["candidate_state"].get("completed_epoch")):
            raise ValueError("candidate epoch envelope disagrees with training state")
        budget = {key: parameters[key] for key in ("epochs", "batch_size", "lr", "seed")}
        budget["patience"] = parameters["early_stopping_patience"]
        if interval and saved is not None and saved.get("completed_batches") != saved["candidate_state"].get("completed_batches"):
            raise ValueError("candidate batch envelope disagrees with training state")
        with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id, subject_id=context.envelope.graph_id,
                            context={"stage_id": context.stage_id, "node_id": context.node_id, "component": context.component}, mode="a") as log:
            log.run_start(**budget, device=runtime.device, model="GNNTopologyModel+PINN" if physics is not None else "GNNTopologyModel",
                          physics_contract=parent.get("physics_contract"), pod_policy="frozen_parent_basis_and_mean",
                          num_params=sum(p.numel() for p in model.parameters()), output_variables=parameters["field_variables"])
            def persist_batch(payload):
                store.save({"candidate_state": payload}, completed_epoch=payload["completed_epoch"],
                           **({"completed_batches": payload["completed_batches"]} if interval else {}))
            def persist(payload):
                persist_batch(payload)
                log.epoch(payload["history"][-1])
            fitted = fit_gnn_candidate(model, data, budget, lineage, candidate_id=value["candidate_id"],
                                       physics_contract=parent.get("physics_contract"),
                                       resume=saved["candidate_state"] if saved is not None else None,
                                       check=lambda point: _check(context, point), on_epoch=persist,
                                       checkpoint_interval_batches=interval, on_batch=persist_batch if interval else None)
            if fitted.resumed_from_epoch and used_source != runtime.run_id and not store.manifest_path.exists():
                # Final/early-stopped recovery emits no new epoch callback. Own a
                # validated copy before delivery, so retry-of-retry can continue.
                persist_batch(saved["candidate_state"])
            log.run_end(best_epoch=fitted.best_epoch, best_val_loss=fitted.best_val_loss, stopped_early=fitted.stopped_early,
                        resumed_from_epoch=fitted.resumed_from_epoch,
                        **({"resumed_from_batch": fitted.resumed_from_batch} if interval else {}))
        resumed = bool(fitted.resumed_from_epoch or fitted.resumed_from_batch)
        history = fitted.history
        payload = {"schema_version": "2.0", "component": context.component, "node_id": context.node_id,
                   "candidate_id": value["candidate_id"], "incremental": lineage, "config": copy.deepcopy(vars(model.config)),
                   "physics_contract": copy.deepcopy(parent.get("physics_contract")),
                   "dataset_fingerprint": identity, "state_dict": {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()},
                   "best_epoch": fitted.best_epoch, "best_val_loss": fitted.best_val_loss, "history": history,
                   "stopped_early": fitted.stopped_early, "completed_epoch": fitted.completed_epoch,
                   "coeff_mse_reduction": history[0]["train_loss"] / max(history[-1]["train_loss"], 1e-12),
                   "resumed_from_epoch": fitted.resumed_from_epoch, "resume_status": "restored" if resumed else "not_requested",
                   "resume_source_job_id": used_source if resumed else "", "pod": pod_payload}
        if interval:
            payload.update(checkpoint_interval_batches=interval, resumed_from_batch=fitted.resumed_from_batch)
        path = runtime.workspace_path(f"checkpoints/{context.node_id}-gnn.pt")
        _save(path, payload, context)
        native = runtime.workspace_path("gnn/gnn_field.pt")
        save_gnn_snapshot(native, model, pod_payload, identity,
                          physics if physics is not None else {"enabled": False, "equations": [], "lambda_pde": 0.},
                          physics_contract=parent.get("physics_contract"),
                          check=lambda: _check(context, "gnn_candidate_native_snapshot"))
        # Job lifecycle, not node success, owns cleanup after decoder/assessment/card.
    return _result(context, path, payload, "predicted_coefficients", "2.0", native=native)


def _save_json(path, payload, context):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        _check(context, "gnn_candidate_card_publish")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def execute_candidate_decoder(context):
    """Deliver full fields only after checking the owned candidate and frozen POD.

    Retains the ordinary decoder's base metrics. Optional paired assessment has
    its own explicit per-variable/global-L2 convention and never approves a model.
    Checkpoints remain owned by the job lifecycle, including on delivery failure.
    """
    from dsnnml.service.gnn_candidate_assessment import compare_gnn_models
    from dsnnml.service.gnn_execution import execute_graph_field_decoder

    value = _candidate(context)
    if context.component != "PODDecoder" or set(context.inputs) != {"coefficients"}:
        raise ValueError("candidate decoder requires coefficients")
    runtime, root = context.runtime, context.runtime.local_workspace()
    source = runtime.metadata.get("source_artifact")
    with open_prepared_gnn_candidate(root, value["recipe"], source,
                                     check=lambda point: _check(context, point)) as (parameters, data, parent, identity):
        ref = context.inputs["coefficients"]
        path = ref.local_path(verify_checksum=False)
        if path is None or ref.kind != "stage_output" or ref.format != "application/x-pytorch" or ref.version != "2.0":
            raise ValueError("candidate decoder requires a native GNN stage output")
        path.absolute().relative_to(root)
        raw = _read_file(path, MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING")
        if ref.checksum != "sha256:" + hashlib.sha256(raw).hexdigest():
            raise ValueError("candidate GNN stage checksum mismatch")
        checkpoint = decode_snapshot_bytes(raw)
        graph = ModelGraph.from_dict(value["recipe"])
        _, network, _ = field_candidate_nodes(graph)
        physics = field_candidate_physics(graph)
        lineage = gnn_candidate_lineage(parameters["incremental"], parent, identity)
        if (not isinstance(checkpoint, dict) or checkpoint.get("schema_version") != "2.0"
                or checkpoint.get("component") != network.component or checkpoint.get("node_id") != network.node_id
                or checkpoint.get("candidate_id") != value["candidate_id"] or checkpoint.get("incremental") != lineage
                or checkpoint.get("physics_contract") != parent.get("physics_contract")
                or checkpoint.get("dataset_fingerprint") != identity or checkpoint.get("config") != parent["config"]):
            raise ValueError("candidate GNN stage identity mismatch")
        pod = checkpoint.get("pod")
        from dsnnml.domain.pod_identity import validate_pod_identity

        validate_pod_identity(pod, expected_definition=parent["pod"].get("component_definition"))
        validate_gnn_pod(pod, parent["pod"]["config"], inference_state=parent["state_dict"],
                         check=lambda: _check(context, "gnn_candidate_decoder_pod"))
        if (json.dumps(pod["fit_report"], sort_keys=True) != json.dumps(parent["pod"]["fit_report"], sort_keys=True)
                or not torch.equal(pod["state_dict"]["explained_var"], parent["pod"]["state_dict"]["explained_var"])):
            raise ValueError("candidate GNN POD report does not belong to parent")
        snapshot = {**parent, "state_dict": checkpoint.get("state_dict"), "pod": pod, "dataset_fingerprint": identity}
        validate_gnn_snapshot(snapshot, parent["config"], parent["state_dict"],
                              physics if physics is not None else {"enabled": False, "equations": [], "lambda_pde": 0.},
                              require_physics_contract=physics is not None,
                              check=lambda: _check(context, "gnn_candidate_decoder_weights"))
        # Bind decoder metadata to admitted data/recipe, not untrusted caller counts.
        metadata = {**runtime.metadata, "execution_shape": "graph_native_explicit_field", "source_artifact": source,
                    **{key: parameters[key] for key in ("condition_variables", "field_variables", "n_rings", "n_sectors", "epochs", "lr")},
                    "split": {"train": len(data.train), "validation": len(data.validation), "holdout": len(data.holdout),
                              "seed": parameters["split_seed"]}, "pinn": physics, "export_onnx": True,
                    "fmu_check": False, "fmu_step_ms": 1., "model_relative_path": "onnx/blackbox_step.onnx"}
        metadata["candidate_evaluation_batch_size"] = parameters["batch_size"]
        metadata.pop("gnn_candidate", None)
        with torch.random.fork_rng(devices=[]):
            result = execute_graph_field_decoder(replace(context, runtime=replace(runtime, metadata=metadata)))
        if not result.artifacts.get("onnx_step_model"):
            raise ValueError("candidate full-field ONNX export failed")
        assessment = None
        spec = parameters["incremental"]
        if "assessment" in spec:
            parent_model = _read_file(root.parent / spec["parent_job_id"] / "onnx/blackbox_step.onnx",
                                      MAX_SNAPSHOT_BYTES, missing_code="PARENT_ARTIFACT_MISSING")
            if hashlib.sha256(parent_model).hexdigest() != spec["model_sha256"]:
                raise ValueError("parent ONNX changed before candidate assessment")
            candidate_model = _read_file(runtime.workspace_path("onnx/blackbox_step.onnx"), MAX_SNAPSHOT_BYTES,
                                         missing_code="PARENT_ARTIFACT_MISSING")
            assessment = compare_gnn_models(parent_model, candidate_model, spec["assessment"], parameters,
                                             parent_pod=parent["pod"], physics_contract=parent.get("physics_contract"),
                                             check=lambda point: _check(context, point))
            lineage["catastrophic_forgetting_evaluated"] = True
        card_path = runtime.workspace_path("card.json")
        card = json.loads(_read_file(card_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING"))
        card["training"]["incremental"] = copy.deepcopy(lineage)
        card["training"].update(batch_size=parameters["batch_size"], seed=parameters["seed"],
                                stopped_early=checkpoint["stopped_early"], epochs_run=checkpoint["completed_epoch"])
        if parameters["checkpoint_interval_batches"]:
            for key in ("checkpoint_interval_batches", "resumed_from_batch", "resumed_from_epoch", "resume_status", "resume_source_job_id"):
                card["training"][key] = checkpoint[key]
                result.outputs["summary"][key] = checkpoint[key]
        result.outputs["summary"]["incremental"] = copy.deepcopy(lineage)
        if assessment is not None:
            card["evaluation"]["candidate_assessment"] = assessment
            result.outputs["summary"]["candidate_assessment"] = assessment
        _save_json(card_path, card, context)
        _save_json(runtime.workspace_path("decoder/base_card.json"), card, context)
    return result


def evaluate_candidate_field(model, reducer, conditions, fields, batch_size, *, physics=None, check=lambda: None):
    """Stream full-field metrics; input holdout stays on CPU, no full GPU batch."""
    from dsnnml.training.streaming_regression import RegressionAccumulator

    if type(batch_size) is not int or not 1 <= batch_size <= 1024 or len(conditions) != len(fields) or not len(fields):
        raise ValueError("invalid candidate evaluation batch or holdout")
    device = next(model.parameters()).device
    accumulator, relative_sum = RegressionAccumulator(["distortion_field"]), 0.
    residuals = {name: 0. for name in physics.manifest["residual_names"]} if physics is not None else None
    with torch.no_grad():
        for start in range(0, len(fields), batch_size):
            check()
            target = fields[start:start + batch_size].to(device)
            prediction = model.reconstruct(conditions[start:start + batch_size].to(device))
            numerator = torch.linalg.norm(target - prediction, dim=-1)
            denominator = torch.linalg.norm(target - reducer.field_mean, dim=-1).clamp(min=1e-12)
            ratios = numerator / denominator
            if not torch.isfinite(ratios).all():
                raise ValueError("nonfinite candidate full-field relative error")
            relative_sum += float(ratios.double().sum().cpu())
            accumulator.update(prediction.reshape(-1, 1).cpu().numpy(), target.reshape(-1, 1).cpu().numpy())
            if physics is not None:
                check()
                for name, value in physics.loss(prediction).residuals.items():
                    residuals[name] += float(value) * (len(target) / len(fields))
    return accumulator.finalize()[0], relative_sum / len(fields), residuals
