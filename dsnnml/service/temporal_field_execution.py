"""Explicit same-grid temporal node handlers; public admission is separate."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.temporal_graph import DATA_PARAMETERS, NETWORK_PARAMETERS, SHAPE
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.training.evaluation_contract import regression_evaluation


def _cancel(context, point):
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(point)


def _data(context):
    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.service.s3_temporal_pod_recovery import checked_reference_path
    from dsnnml.training.temporal_field_data import load_temporal_field

    if context.runtime is None or context.runtime.metadata.get("execution_shape") != SHAPE:
        raise ValueError("same-grid temporal execution shape is required")
    source = (context.inputs["snapshots"] if context.component == "PODReducer"
              else ArtifactRef.from_value(context.runtime.metadata.get("source_artifact")))
    if source.format not in {"npz", "application/x-npz"} or not source.checksum:
        raise ValueError("temporal source requires NPZ format and checksum")
    if source.metadata.get("contract_id", "same-grid-temporal-v1") != "same-grid-temporal-v1":
        raise ValueError("temporal source contract_id must be same-grid-temporal-v1")
    path = checked_reference_path(context, source)
    if path is None or not path.is_file():
        raise ValueError("temporal source must be materialized locally")
    parameters = context.runtime.metadata.get("data_parameters")
    if not isinstance(parameters, dict) or set(parameters) - DATA_PARAMETERS:
        raise ValueError("invalid temporal data parameters")
    strict = context.runtime.metadata.get("s3_strict_resume") is True
    if strict:
        require_independent_path(path)
    try:
        return load_temporal_field(path, **parameters, check=lambda: _cancel(context, "temporal_read_data"))
    finally:
        if strict:
            require_independent_path(path)


def _directory(context):
    # Do not turn client-provided node IDs into directory traversal paths.
    stem = hashlib.sha256(context.node_id.encode()).hexdigest()[:24]
    directory = context.runtime.workspace_path("temporal/" + stem)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _upstream(context, port):
    from dsnnml.service.s3_temporal_pod_recovery import checked_reference_path

    artifact = context.inputs[port]
    if artifact.kind != "stage_output" or artifact.format != "pytorch" or not artifact.checksum:
        raise ValueError("temporal upstream must be a checksum-pinned stage artifact")
    path = checked_reference_path(context, artifact)
    if path is None or not path.is_file():
        raise ValueError("temporal upstream is not materialized")
    # Cross-Run restore must first import artifacts into the destination Run.
    path.resolve().relative_to(context.runtime.local_workspace())
    return artifact, path


def _reference(context, path, data, basis, *, port, format="pytorch"):
    from dsnnml.training.temporal_field_training import temporal_source_identity

    return ArtifactRef.from_local_file(
        f"{context.runtime.run_id}:{context.node_id}:{port}", path, format=format,
        kind="model" if format == "onnx" else "stage_output",
        metadata={"execution_shape": SHAPE, "node_id": context.node_id,
                  "execution_fingerprint": context.execution_fingerprint,
                  "source_identity": temporal_source_identity(data), "basis_identity": basis},
    )


def _stage_outputs(context, ref):
    return {"basis_identity": ref.metadata["basis_identity"], "stage_state": {
        "schema_version": "1.0", "execution_shape": SHAPE,
        "component": context.component, "node_id": context.node_id,
        "execution_fingerprint": context.execution_fingerprint,
        "checkpoint": str(ref.local_path()), "checksum": ref.checksum,
        "source_identity": ref.metadata["source_identity"],
        "basis_identity": ref.metadata["basis_identity"],
    }}


def _json(path, payload):
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def execute_temporal_node(context):
    """Consume the same transport-safe context used by other isolated workers."""
    if context.runtime is not None and "temporal_candidate" in context.runtime.metadata:
        from dsnnml.service.temporal_candidate_stages import execute_temporal_candidate_node

        return execute_temporal_candidate_node(context)
    from dsnnml.training.temporal_field_artifact import (
        load_temporal_field_model,
        load_temporal_projection,
        save_temporal_field,
        save_temporal_projection,
    )
    from dsnnml.training.temporal_field_training import (
        prepare_temporal_projection,
        temporal_source_identity,
        train_temporal_coefficients,
    )

    ports = {"PODReducer": ({"snapshots"}, {"coefficients"}),
             "LSTMBlackbox": ({"coefficients"}, {"predicted_coefficients"}),
             "PODDecoder": ({"coefficients"}, {"reconstructed_field"})}
    expected = ports.get(context.component)
    if expected is None or set(context.inputs) != expected[0]:
        raise ValueError("invalid temporal node inputs or component")
    if context.envelope is None or set(context.envelope.output_ports) != expected[1]:
        raise ValueError("invalid temporal node output ports")
    parameters = context.parameters
    from dsnnml.domain.temporal_design import bind_temporal_definitions, model_temporal_definitions

    definitions = context.runtime.metadata.get("component_definitions", {})
    if definitions:
        if str(context.runtime.device) != "cpu":
            raise ValueError("derived temporal composition requires CPU")
        if context.component in {"PODReducer", "LSTMBlackbox"}:
            if parameters.get("component_definition") != definitions.get(context.component):
                raise ValueError("temporal runtime definition differs from node")
            if context.component == "PODReducer":
                from dsnnml.domain.pod_identity import resolve_field_pod_parameters

                parameters = resolve_field_pod_parameters(parameters)
            else:
                if set(parameters) - {"component_definition", "epochs", "batch_size", "lr", "seed", "checkpoint_interval_batches"}:
                    raise ValueError("derived temporal LSTM structure cannot be repeated")
                parameters = dict(parameters, **{k: definitions["LSTMBlackbox"]["architecture"][k]
                                                for k in ("hidden_dims", "dropout")})
            parameters.pop("component_definition")
    allowed = ({"n_modes", "energy_threshold"} if context.component == "PODReducer"
               else NETWORK_PARAMETERS if context.component == "LSTMBlackbox" else set())
    if set(parameters) - allowed:
        raise ValueError("unsupported temporal node parameters")
    _cancel(context, "temporal_node_start")
    phase_execution = context.component != "PODDecoder" and ("s3_temporal_pretraining_claim" in context.runtime.metadata
                       or context.component == "PODReducer" and context.runtime.metadata.get("s3_strict_resume") is True
                       and bool(context.runtime.metadata.get("resume_source_run_id")))
    if phase_execution:
        from dsnnml.service.temporal_pretraining_execution import require_pretraining

        require_pretraining(context, clean_pod=context.component == "PODReducer")
    delivery_check = None
    if context.component == "PODDecoder" and context.runtime.metadata.get("s3_strict_resume") is True:
        from dsnnml.service.temporal_delivery_provenance import prepare_delivery

        delivery_check = prepare_delivery(context)
    data = _data(context)
    directory = _directory(context)
    def check(point):
        _cancel(context, point)
    if context.component == "PODReducer":
        if definitions:
            from dsnnml.domain.algorithm_definition import algorithm_definition_plan

            train = data.plans["train"]
            algorithm_definition_plan(definitions["PODReducer"],
                {"samples": train.stop - train.start, "features": data.flat_fields.shape[1]})
        projection = prepare_temporal_projection(data, **parameters, check=check)
        if phase_execution:
            require_pretraining(context)
        if definitions:
            projection.pod.component_definition = definitions["PODReducer"]
        path = directory / "projection.pt"
        save_temporal_projection(projection, data, path, node_id=context.node_id,
                                 execution_fingerprint=context.execution_fingerprint)
        ref = _reference(context, path, data, projection.basis_identity, port="coefficients")
        _cancel(context, "temporal_pod_complete")
        if phase_execution:
            require_pretraining(context)
        return NodeExecutionResult(metrics=projection.report, artifacts={"checkpoint": str(path)},
                                   output_artifacts={"coefficients": ref}, outputs=_stage_outputs(context, ref))
    ref, path = _upstream(context, "coefficients")
    metadata = ref.metadata
    if metadata.get("execution_shape") != SHAPE or metadata.get("source_identity") != temporal_source_identity(data):
        raise ValueError("temporal upstream source identity mismatch")
    identity = dict(sha256=ref.checksum.split(":")[-1], node_id=metadata.get("node_id"),
                    execution_fingerprint=metadata.get("execution_fingerprint"))
    if context.component == "LSTMBlackbox":
        projection = load_temporal_projection(path, data, **identity)
        if getattr(projection.pod, "component_definition", None) != definitions.get("PODReducer"):
            raise ValueError("temporal projection definition mismatch")
        if metadata.get("basis_identity") != projection.basis_identity:
            raise ValueError("temporal upstream basis identity mismatch")
        if definitions:
            from dsnnml.domain.lstm_architecture import lstm_architecture_plan

            lstm_architecture_plan(definitions["LSTMBlackbox"], projection.pod.config.n_modes, projection.pod.config.n_modes)
        progress = {}
        if "temporal_training_id" in context.runtime.metadata:
            from dsnnml.service.temporal_ordinary_training import train_ordinary_temporal

            fit, progress = train_ordinary_temporal(context, data, projection, parameters, check)
        else:
            fit = train_temporal_coefficients(data, projection, **parameters, device=context.runtime.device, check=check)
        if definitions:
            bind_temporal_definitions(fit.model, definitions)
        path = directory / "model.pt"
        save_temporal_field(fit, path, node_id=context.node_id, execution_fingerprint=context.execution_fingerprint,
                            data=data)
        ref = _reference(context, path, data, fit.basis_identity, port="predicted_coefficients")
        if progress:
            from dataclasses import replace

            ref = replace(ref, metadata={**ref.metadata, "ordinary_progress": progress})
        _cancel(context, "temporal_network_complete")
        return NodeExecutionResult(metrics={"best_epoch": fit.best_epoch}, artifacts={"checkpoint": str(path)},
                                   output_artifacts={"predicted_coefficients": ref}, outputs=_stage_outputs(context, ref))
    fit = load_temporal_field_model(path, **identity)
    if model_temporal_definitions(fit.model) != definitions:
        raise ValueError("temporal final definitions mismatch")
    if fit.source_identity != temporal_source_identity(data):
        raise ValueError("temporal model source identity mismatch")
    if metadata.get("basis_identity") != fit.basis_identity:
        raise ValueError("temporal upstream basis identity mismatch")
    # _deliver checks this exact fit and its complete source immediately
    # before export, then after export, around card writes and before return.
    return _deliver(context, data, fit, directory, ordinary_progress=metadata.get("ordinary_progress"),
                    source_check=(lambda: delivery_check(fit)) if delivery_check is not None else None)


def _deliver(context, data, fit, directory, *, candidate_details=None, assessment_callback=None, evaluation_batch_size=3,
             ordinary_progress=None, source_check=None):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    from dsnnml.service.temporal_inference_metadata import (
        stamp_temporal_export,
        write_temporal_metadata,
    )
    from dsnnml.training.temporal_field_training import evaluate_temporal_field

    model_path = context.runtime.workspace_path(context.runtime.metadata.get("model_relative_path", "onnx/blackbox_step.onnx"))
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_name("." + model_path.name + "." + uuid.uuid4().hex + ".tmp")
    width = fit.model.sequence_length * fit.model.field_dim
    _cancel(context, "temporal_before_export")
    if source_check is not None:
        source_check()
    try:
        torchscript_export(fit.model, torch.zeros(1, width), str(temporary), opset_version=17, dynamo=False,
                          input_names=["history"], output_names=["next_field"],
                          dynamic_axes={"history": {0: "batch"}, "next_field": {0: "batch"}})
        stamp_temporal_export(context, model_path=temporary, data=data, fit=fit)
        onnx.checker.check_model(onnx.load(str(temporary)))
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])

        def predict(histories):
            actual = session.run(None, {"history": histories.cpu().numpy()})[0]
            expected = fit.model(histories).cpu().numpy()
            if actual.shape != expected.shape:
                raise ValueError("temporal ONNX output shape mismatch")
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
            return actual

        # Evaluate the actual delivered operator, while checking PyTorch parity.
        metrics = evaluate_temporal_field(fit, data, batch_size=evaluation_batch_size, predict=predict,
                                          check=lambda point: _cancel(context, point))
        _cancel(context, "temporal_after_export_validation")
        if source_check is not None:
            source_check()
        os.replace(temporary, model_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    summary = {"mse": metrics["aggregate_mse"], "mae": metrics["aggregate_mae"],
               "rmse": float(np.sqrt(metrics["aggregate_mse"])),
               "max_error": max(row["max_absolute_error"] for row in metrics["per_variable"].values()),
               "evaluation": metrics, "onnx_step_model": str(model_path),
               "delivery_type": "same_grid_temporal_predictor", "basis_identity": fit.basis_identity}
    card = {"schema_version": "1.0", "generated_at": datetime.now(timezone.utc).isoformat(),
            "job_id": context.runtime.run_id, "subject_id": context.runtime.run_id,
            "subject_name": "Same-grid temporal field", "architecture": (
                "POD-LSTM-residual-decoder" if hasattr(fit.model, "decoder_hidden") else "POD-LSTM-PODDecoder"),
            "framework": f"PyTorch {torch.__version__}",
            "num_params": sum(value.numel() for value in fit.model.parameters()),
            "input_variables": list(data.field_variables), "output_variables": list(data.field_variables),
            "normalization": {"applied": True, "fit_split": "train"},
            "training": {"mode": "joint" if hasattr(fit.model, "decoder_hidden") else "staged", "device": context.runtime.device, "epochs": len(fit.history), "best_epoch": fit.best_epoch,
                         "resume_supported": False},
            "evaluation": regression_evaluation({"summary": summary, "per_variable": metrics["per_variable"],
                           "sample_count": metrics["sample_count"], "source": "test_snapshots_only"}),
            "physics": {"enabled": False}, "artifacts": {"onnx_step_model": str(model_path)},
            "extra": {"input_shape": ["batch", width], "output_shape": ["batch", fit.model.field_dim],
                      "point_ids": list(data.point_ids), "time_step": fit.time_step,
                      "sequence_length": fit.model.sequence_length, "evaluation_mode": "observed_history_one_step"}}
    if "joint" in fit.pod_report:
        card["training"]["joint"] = fit.pod_report["joint"]
        summary["joint"] = fit.pod_report["joint"]
    from dsnnml.domain.temporal_design import model_temporal_definitions

    definitions = model_temporal_definitions(fit.model)
    if definitions:
        card["extra"]["component_definitions"] = definitions
    if ordinary_progress is not None:
        card["training"].update(ordinary_progress)
        summary.update(ordinary_progress)
    if candidate_details is not None:
        card["normalization"] = {"applied": True, "fit_split": "parent_train",
                                  "policy": candidate_details["training_evidence"]["normalization_policy"],
                                  "source_identity": candidate_details["training_evidence"]["frozen_parent"]["normalization_source_identity"]}
        card["training"].update(resume_supported=True, incremental=candidate_details["lineage"],
                                 resumed_from_epoch=candidate_details["resumed_from_epoch"],
                                 resume_source_job_id=candidate_details["resume_source_job_id"])
        card["training"]["training_evidence"] = candidate_details["training_evidence"]
        summary.update(incremental=candidate_details["lineage"], resumed_from_epoch=candidate_details["resumed_from_epoch"],
                       resume_source_job_id=candidate_details["resume_source_job_id"])
        for key in ("resumed_from_batch", "checkpoint_interval_batches"):
            card["training"][key] = candidate_details.get(key, 0)
            summary[key] = candidate_details.get(key, 0)
    if assessment_callback is not None:
        assessment = assessment_callback(model_path.read_bytes())
        summary["candidate_assessment"] = assessment
        card["evaluation"]["candidate_assessment"] = assessment
    _cancel(context, "temporal_before_card")
    if source_check is not None:
        source_check()
    _json(directory / "card.json", card)
    if source_check is not None:
        source_check()
    _json(context.runtime.workspace_path("card.json"), card)
    metadata_receipt = write_temporal_metadata(context, model_path=model_path)
    result = NodeExecutionResult(metrics={"mse": summary["mse"], "mae": summary["mae"]},
                               artifacts={"model": str(model_path), "base_card": str(directory / "card.json")},
                               output_artifacts={"reconstructed_field": _reference(
                                   context, model_path, data, fit.basis_identity, port="reconstructed_field", format="onnx")},
                               outputs={"summary": summary})
    if metadata_receipt is not None:
        result.outputs["inference_metadata"] = metadata_receipt
    if source_check is not None:
        source_check()
    return result
