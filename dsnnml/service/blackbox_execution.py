"""Graph-native execution snapshot for the LSTM blackbox component."""

from __future__ import annotations

import math
import typing as _typing
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.blackbox_rules import blackbox_graph_rule_spec
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.training.config import (
    DataPipelineConfig,
    DatasetSplitterConfig,
    EarlyStoppingConfig,
    EvaluationConfig,
    ExportConfig,
    IOSpec,
    LRSchedulerConfig,
    ModelConfig,
    ONNXExportConfig,
    PINNTrainConfig,
    PrimaryModelConfig,
    QualityCheckerConfig,
    ReaderConfig,
    TrainingConfig,
    TrainingRunConfig,
    VariableSpec,
    WindowerConfig,
)


def _positive_int(parameters: _typing.Dict[str, Any], name: str, default: int) -> int:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_float(
    parameters: _typing.Dict[str, Any],
    name: str,
    default: float,
    *,
    minimum: _typing.Union[float, None] = None,
    maximum: _typing.Union[float, None] = None,
) -> float:
    value = parameters.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite number")
    if minimum is not None and result < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    if maximum is not None and result > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return result


def _string_list(parameters: _typing.Dict[str, Any], name: str) -> _typing.List[str]:
    value = parameters.get(name)
    if (
        not isinstance(value, list)
        or not value
        or not all(isinstance(item, str) and item.strip() for item in value)
    ):
        raise ValueError(f"{name} must be a non-empty list of strings")
    normalized = [item.strip() for item in value]
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{name} must not contain duplicates")
    return normalized


def _variable_specs(
    names: _typing.List[str],
    raw_units: Any,
) -> _typing.List[VariableSpec]:
    if raw_units is None:
        units: _typing.Dict[str, str] = {}
    elif isinstance(raw_units, dict) and all(
        isinstance(name, str) and isinstance(unit, str) for name, unit in raw_units.items()
    ):
        units = raw_units
    else:
        raise ValueError("variable_units must be an object of string values")
    return [VariableSpec(name=name, unit=units.get(name, "dimensionless")) for name in names]


def _pinn_config(
    profile: GraphExecutionProfile,
    target_node_id: str,
) -> _typing.Union[PINNTrainConfig, None]:
    spec = blackbox_graph_rule_spec(profile.graph, target_node_id)
    return PINNTrainConfig(**spec) if spec is not None else None


def build_graph_native_blackbox_config(
    profile: GraphExecutionProfile,
    artifact_bindings: ArtifactBindingSet,
    *,
    job_id: str,
    job_dir: Path,
) -> TrainingConfig:
    """Build the typed training snapshot without reading a YAML file."""
    if not profile.graph_native_blackbox:
        raise ValueError("LSTMBlackbox graph-native contract is incomplete")
    node = next(node for node in profile.graph.nodes if node.component == "LSTMBlackbox")
    parameters = dict(node.parameters)
    definition = None
    if "component_definition" in parameters:
        from dsnnml.domain.lstm_architecture import lstm_definition_for_parameters

        definition = lstm_definition_for_parameters(parameters)
        parameters.update(hidden_dims=definition["architecture"]["hidden_dims"],
                          dropout=definition["architecture"]["dropout"])
    inputs = artifact_bindings.for_node(node.node_id)
    if set(inputs) != {"training_data"}:
        raise ValueError("LSTMBlackbox requires exactly one training_data input")
    artifact = inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {
        "parquet",
        "application/parquet",
    }:
        raise ValueError("LSTMBlackbox training_data format must be parquet")
    source_path = artifact.local_path()
    if source_path is None:
        raise ValueError("algorithm runtime cannot materialize remote training_data artifact")
    if source_path.is_file() and source_path.suffix.lower() not in {
        ".parquet",
        ".pq",
    }:
        raise ValueError("LSTMBlackbox training_data must be Parquet or a Parquet directory")
    if not source_path.is_file() and not source_path.is_dir():
        raise ValueError("LSTMBlackbox training_data does not exist")

    input_variables = _string_list(parameters, "input_variables")
    output_variables = _string_list(parameters, "output_variables")
    hidden_dims = parameters.get("hidden_dims", [256, 128, 64])
    if (
        not isinstance(hidden_dims, list)
        or not hidden_dims
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in hidden_dims
        )
    ):
        raise ValueError("hidden_dims must be a non-empty list of positive integers")

    variable_mapping = parameters.get("variable_mapping", {})
    if not isinstance(variable_mapping, dict) or not all(
        isinstance(source, str) and isinstance(target, str)
        for source, target in variable_mapping.items()
    ):
        raise ValueError("variable_mapping must be an object of string values")

    seq_len = _positive_int(parameters, "seq_len", 200)
    stride = _positive_int(parameters, "stride", 1)
    batch_size = _positive_int(parameters, "batch_size", 64)
    epochs = _positive_int(parameters, "epochs", 100)
    attention_heads = _positive_int(parameters, "attention_heads", 4)
    dropout = _finite_float(
        parameters,
        "dropout",
        0.1,
        minimum=0.0,
        maximum=1.0,
    )
    if dropout == 1.0:
        raise ValueError("dropout must be less than 1")
    lr = _finite_float(parameters, "lr", 3.0e-4, minimum=0.0)
    if lr == 0.0:
        raise ValueError("lr must be greater than 0")

    train_ratio = _finite_float(parameters, "train_ratio", 0.7, minimum=0.0, maximum=1.0)
    val_ratio = _finite_float(parameters, "val_ratio", 0.15, minimum=0.0, maximum=1.0)
    test_ratio = _finite_float(parameters, "test_ratio", 0.15, minimum=0.0, maximum=1.0)
    if min(train_ratio, val_ratio, test_ratio) <= 0.0:
        raise ValueError("train/val/test ratios must be greater than 0")
    if not math.isclose(
        train_ratio + val_ratio + test_ratio,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("train/val/test ratios must sum to 1")

    scheduler = str(parameters.get("lr_scheduler", "cosine"))
    if scheduler not in {"cosine", "none"}:
        raise ValueError("lr_scheduler must be cosine or none")
    optimizer = str(parameters.get("optimizer", "adamw"))
    if optimizer != "adamw":
        raise ValueError("optimizer must be adamw")

    units = parameters.get("variable_units")
    seed = parameters.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    model_parameters = {
        "hidden_dims": list(hidden_dims),
        "attention_heads": attention_heads,
        "seq_len": seq_len,
        "dropout": dropout,
        "seed": seed,
    }
    interval = parameters.get("checkpoint_interval_batches", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("checkpoint_interval_batches must be a nonnegative integer")
    if interval:
        from dsnnml.domain.lstm_incremental import lstm_candidate_node

        lstm_candidate_node(profile.graph)
        model_parameters["checkpoint_interval_batches"] = interval
    if definition is not None:
        for name in ("hidden_dims", "dropout", "attention_heads"):
            model_parameters.pop(name)
        model_parameters["component_definition"] = definition
    if "incremental" in parameters:
        from dsnnml.domain.incremental import validate_incremental
        from dsnnml.domain.lstm_incremental import lstm_candidate_node

        lstm_candidate_node(profile.graph)
        validate_incremental(parameters["incremental"], parameters, "LSTMBlackbox")
        if epochs > 256 or batch_size > 1024 or lr > 1:
            raise ValueError("LSTM incremental requires epochs<=256, batch_size<=1024 and lr<=1")
        model_parameters["incremental"] = parameters["incremental"]
    return TrainingConfig(
        subject_id=profile.graph.graph_id,
        subject_name=profile.graph.name,
        data_pipeline=DataPipelineConfig(
            reader=ReaderConfig(
                tool="ArtifactReader",
                source_path=str(source_path),
                channels=len(input_variables) + len(output_variables),
                format="parquet",
                variable_mapping=dict(variable_mapping),
            ),
            quality_checker=QualityCheckerConfig(tool="DataQualityChecker"),
            windower=WindowerConfig(
                tool="TimeSeriesWindower",
                seq_len=seq_len,
                step_ms=_positive_int(parameters, "step_ms", 10),
                stride=stride,
            ),
            dataset_splitter=DatasetSplitterConfig(
                tool="DatasetSplitter",
                output_dir=str(job_dir / "data_splits"),
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                test_ratio=test_ratio,
                split_strategy="temporal",
                dvc_enabled=False,
            ),
        ),
        model=ModelConfig(
            primary=PrimaryModelConfig(
                architecture="LSTMBlackbox",
                input_spec=IOSpec(variables=_variable_specs(input_variables, units)),
                output_spec=IOSpec(variables=_variable_specs(output_variables, units)),
                config=model_parameters,
            ),
            pinn=_pinn_config(profile, node.node_id),
        ),
        training=TrainingRunConfig(
            executor="TrainingExecutor",
            epochs=epochs,
            lr=lr,
            batch_size=batch_size,
            checkpoint_dir=str(job_dir / "checkpoints"),
            early_stopping=EarlyStoppingConfig(
                patience=_positive_int(
                    parameters,
                    "early_stopping_patience",
                    10,
                ),
                min_delta=_finite_float(
                    parameters,
                    "early_stopping_min_delta",
                    1.0e-5,
                    minimum=0.0,
                ),
            ),
            lr_scheduler=LRSchedulerConfig(type=scheduler),
            optimizer=optimizer,
        ),
        evaluation=EvaluationConfig(),
        export=ExportConfig(
            onnx=ONNXExportConfig(
                output_path=str(job_dir / "onnx" / "blackbox_step.onnx"),
                opset=_positive_int(parameters, "onnx_opset", 18),
                optimize=bool(parameters.get("onnx_simplify", True)),
            )
        ),
        job_id=job_id,
    )


def blackbox_constraints(cfg, input_variables, output_variables):
    """One physics resolution rule shared by preflight and actual training."""
    from dsnnml.training.constraint_registry import (
        build_blackbox_constraints,
        build_candidate_blackbox_constraints,
    )

    parameters = cfg.model.primary.config or {}
    strict_physics = cfg.model.pinn is not None and any(
        key in parameters for key in ("incremental", "component_definition"))
    builder = build_candidate_blackbox_constraints if strict_physics else build_blackbox_constraints
    return builder(cfg.model.pinn, input_variables=input_variables, output_variables=output_variables)


def blackbox_preprocessing(cfg, parquet_config, constraint_bundle):
    return {
        "seq_len": parquet_config.seq_len, "stride": parquet_config.stride,
        "variable_mapping": dict(parquet_config.variable_mapping),
        "train_ratio": parquet_config.train_ratio, "val_ratio": parquet_config.val_ratio,
        "test_ratio": parquet_config.test_ratio,
        "step_ms": cfg.data_pipeline.windower.step_ms,
        "input_units": [value.unit for value in cfg.model.primary.input_spec.variables],
        "output_units": [value.unit for value in cfg.model.primary.output_spec.variables],
        "pinn_enabled": constraint_bundle.enabled, "pinn_equations": constraint_bundle.equations,
        "pinn_lambda": constraint_bundle.weight,
    }


def execute_graph_native_blackbox(context):
    """Train and deliver a graph-native LSTM from a JSON config snapshot."""
    if context.runtime is not None and context.runtime.metadata.get("execution_shape") == "cnn_temporal_v1":
        from dsnnml.service.cnn_temporal_execution import execute_cnn_temporal_node

        return execute_cnn_temporal_node(context)
    if (
        context.runtime is not None
        and context.runtime.metadata.get("execution_shape") == "same_grid_temporal_v1"
    ):
        from dsnnml.service.temporal_field_execution import execute_temporal_node

        return execute_temporal_node(context)
    import torch
    import torch.nn as nn

    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.training.builder import (
        build_model,
        build_parquet_config,
        build_trainer_config,
    )
    from dsnnml.training.config import training_config_from_snapshot
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.metrics import compute_metrics
    from dsnnml.training.parquet_data import make_parquet_loaders
    from dsnnml.training.report import ModelReportGenerator
    from dsnnml.training.resume_checkpoint import RunCheckpointStore
    from dsnnml.training.trainer import Trainer

    runtime = context.runtime
    if runtime is None:
        raise ValueError("graph-native LSTM requires node runtime resources")
    metadata = runtime.metadata
    if metadata.get("execution_shape") != "graph_native_blackbox":
        raise ValueError("graph-native LSTM execution shape is invalid")
    if "overrides" in metadata:
        raise ValueError("LSTM runtime overrides are unsupported; use recipe parameters")
    snapshot = metadata.get("training_config")
    if not isinstance(snapshot, dict):
        raise ValueError("graph-native LSTM training config must be an object")
    cfg = training_config_from_snapshot(snapshot)
    interval = cfg.model.primary.config.get("checkpoint_interval_batches", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid LSTM checkpoint_interval_batches")
    if interval and runtime.device != "cpu":
        raise ValueError("LSTM batch recovery requires explicit CPU execution")
    if ("incremental" in (cfg.model.primary.config or {})
            and cfg.model.pinn is not None and runtime.device != "cpu"):
        raise ValueError("LSTM physics candidates require explicit CPU execution")
    if "component_definition" in (cfg.model.primary.config or {}) and runtime.device != "cpu":
        raise ValueError("custom LSTM execution is CPU-only")
    delivery_options = metadata.get("delivery_options") or {}

    inputs = context.inputs
    if set(inputs) != {"training_data"}:
        raise ValueError("graph-native LSTM requires the training_data input")
    artifact = inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {
        "parquet",
        "application/parquet",
    }:
        raise ValueError("graph-native LSTM training_data format must be parquet")
    source_path = artifact.local_path()
    if source_path is None:
        raise ValueError("graph-native LSTM training_data is not materialized")
    if source_path.is_file() and source_path.suffix.lower() not in {
        ".parquet",
        ".pq",
    }:
        raise ValueError("graph-native LSTM training_data must be Parquet")
    if not source_path.is_file() and not source_path.is_dir():
        raise ValueError("graph-native LSTM training_data does not exist")
    cfg.data_pipeline.reader.source_path = str(source_path)
    cfg.data_pipeline.dataset_splitter.output_dir = str(runtime.workspace_path("data_splits"))
    cfg.training.checkpoint_dir = str(runtime.workspace_path("checkpoints"))
    model_relative_path = str(metadata.get("model_relative_path") or "onnx/blackbox_step.onnx")
    cfg.export.onnx.output_path = str(runtime.workspace_path(model_relative_path))

    parquet_config = build_parquet_config(cfg)
    from dsnnml.service.lstm_snapshot import save_lstm_snapshot, window_dataset_fingerprint

    def snapshot_check():
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("lstm_native_snapshot")

    incremental = cfg.model.primary.config.get("incremental")
    if incremental is not None:
        from dsnnml.service.lstm_candidate_data import open_lstm_candidate_data

        with open_lstm_candidate_data(artifact.to_dict(), parquet_config, check=lambda point: snapshot_check()) as (_, loaders, dataset_fingerprint):
            train_loader, validation_loader, test_loader = loaders
    else:
        train_loader, validation_loader, test_loader = make_parquet_loaders(parquet_config)
        dataset_fingerprint = window_dataset_fingerprint(
            (train_loader, validation_loader, test_loader), snapshot_check,
        )
    seed = cfg.model.primary.config.get("seed", 0)
    torch.manual_seed(seed)
    statistics = build_model(cfg).compute_normalization_stats(train_loader)
    model = build_model(cfg, statistics).to(runtime.device)
    if interval:
        from torch.utils.data import DataLoader

        train_loader = DataLoader(train_loader.dataset, batch_size=parquet_config.batch_size,
                                  shuffle=True, generator=torch.Generator().manual_seed(seed))
    input_variables = [variable.name for variable in cfg.model.primary.input_spec.variables]
    output_variables = [variable.name for variable in cfg.model.primary.output_spec.variables]
    constraint_bundle = blackbox_constraints(cfg, input_variables, output_variables)
    preprocessing = blackbox_preprocessing(cfg, parquet_config, constraint_bundle)
    lineage = None
    if incremental is not None:
        from dsnnml.service.lstm_incremental import load_lstm_parent

        lineage = load_lstm_parent(runtime.local_workspace(), incremental, model, preprocessing, dataset_fingerprint)
    output_mean, output_std = model.output_mean, model.output_std

    def normalized_loss(current_model, inputs_value, targets_value):
        predictions = current_model(inputs_value.to(runtime.device))
        targets = targets_value.to(runtime.device)
        data_loss = nn.functional.mse_loss(
            (predictions - output_mean) / output_std,
            (targets - output_mean) / output_std,
        )
        if constraint_bundle.enabled:
            return data_loss + constraint_bundle.weight * constraint_bundle.penalty(
                predictions,
                inputs_value.to(runtime.device),
                current_model,
            )
        return data_loss

    trainer_config = build_trainer_config(cfg, device=runtime.device)
    resume_source_run_id = str(metadata.get("resume_source_run_id") or "")
    require_independent_path(runtime.workspace_path("checkpoints/in_progress"))
    resume_store = RunCheckpointStore(
        runtime.workspace_path("checkpoints/in_progress"),
        component=context.component,
        node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
        run_id=runtime.run_id,
        # Explicit retries must not replace an invalid direct source with an
        # unrelated order. Keep optional lookup only for ordinary new orders.
        checkpoint_index=(CheckpointIndex(runtime.local_workspace().parent)
                          if incremental is None and not interval and not resume_source_run_id else None),
        write_guard=require_independent_path,
        read_guard=require_independent_path,
    )
    resume_source = None
    if resume_source_run_id:
        resume_source = runtime.sibling_workspace(resume_source_run_id)
    event_path = runtime.workspace_path("events.jsonl")
    with TrainingLogger(
        event_path,
        job_id=cfg.job_id,
        subject_id=cfg.subject_id,
        context={
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
        },
    ) as event_log:
        training_result = Trainer(trainer_config).fit(
            model,
            train_loader,
            validation_loader,
            loss_fn=normalized_loss,
            event_logger=event_log,
            cancellation_token=context.cancellation_token,
            resume_store=resume_store,
            resume_source_root=(
                resume_source / "checkpoints" / "in_progress" if resume_source is not None else None
            ),
            resume_source_job_id=resume_source_run_id,
            data_fingerprint=dataset_fingerprint,
            require_resume=bool(resume_source_run_id),
            exact_cpu_resume=bool(interval or (incremental is not None and cfg.model.pinn is not None)),
            checkpoint_interval_batches=interval,
            defer_checkpoint_cleanup=bool(interval),
            retain_checkpoint_on_return=incremental is not None,
        )

    token = context.cancellation_token
    if token is not None:
        token.raise_if_requested("blackbox_before_test")
    model.eval()
    predictions = []
    targets = []
    test_inputs = []
    with torch.no_grad():
        for inputs_value, targets_value in test_loader:
            if token is not None:
                token.raise_if_requested("blackbox_test_batch")
            predictions.append(model(inputs_value.to(runtime.device)).cpu())
            targets.append(targets_value)
            test_inputs.append(inputs_value)
    metrics = compute_metrics(
        torch.cat(predictions),
        torch.cat(targets),
        output_variables,
    )
    physics_residuals = {}
    from dsnnml.training.constraint_registry import blackbox_constraint_details

    physics_details = blackbox_constraint_details(constraint_bundle)
    if constraint_bundle.diagnostic_constraints:
        with torch.no_grad():
            physics_residuals = constraint_bundle.diagnostics(
                torch.cat(predictions).to(runtime.device),
                torch.cat(test_inputs).to(runtime.device),
                model,
            )
    stage_results = [
        {
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
            "status": "succeeded",
            "metrics": {
                "best_epoch": training_result.best_epoch,
                "best_val_loss": float(training_result.best_val_loss),
                "r2": float(metrics.r2),
            },
        }
    ]

    onnx_path = None
    fmu_report = None
    if token is not None:
        token.raise_if_requested("blackbox_before_export")
    onnx_path = _export_graph_blackbox_onnx(
        model,
        cfg,
        runtime.device,
        simplify=bool(delivery_options.get("onnx_simplify", cfg.export.onnx.optimize)),
    )
    if bool(delivery_options.get("fmu_readiness_check", True)):
        fmu_report = _graph_blackbox_fmu_readiness(onnx_path, cfg)

    if token is not None:
        token.raise_if_requested("blackbox_before_card")
    assessment = None
    if incremental is not None and "assessment" in incremental:
        import hashlib

        from dsnnml.service.candidate_parent import _read_file
        from dsnnml.service.lstm_candidate_assessment import compare_lstm_models
        from dsnnml.service.lstm_snapshot import model_configuration

        parent_path = runtime.sibling_workspace(incremental["parent_job_id"]) / "onnx/blackbox_step.onnx"
        parent_bytes = _read_file(parent_path, 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                                  read_guard=require_independent_path)
        if hashlib.sha256(parent_bytes).hexdigest() != incremental["model_sha256"]:
            raise ValueError("LSTM assessment parent model checksum mismatch")
        assessment = compare_lstm_models(
            parent_bytes, _read_file(Path(onnx_path), 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                                     read_guard=require_independent_path),
            incremental["assessment"], model_configuration(model), parquet_config, check=lambda point: snapshot_check(),
        )
        for path in (parent_path, Path(onnx_path)):
            require_independent_path(path)
        lineage["retention_regression_evaluated"] = True
    native_snapshot = save_lstm_snapshot(
        runtime.workspace_path("lstm/lstm_blackbox.pt"), model, preprocessing, dataset_fingerprint,
        check=snapshot_check,
    )
    generator = ModelReportGenerator()
    card = generator.generate(
        model=model,
        metrics=metrics,
        training_result=training_result,
        job_id=cfg.job_id,
        subject_id=cfg.subject_id,
        subject_name=cfg.subject_name,
        architecture=cfg.model.primary.architecture,
        input_variables=input_variables,
        output_variables=output_variables,
        hyperparams={
            "epochs": trainer_config.epochs,
            "lr": trainer_config.lr,
            "batch_size": parquet_config.batch_size,
            "seq_len": parquet_config.seq_len,
            "stride": parquet_config.stride,
            "seed": seed,
        },
        artifacts={
            "data_source": parquet_config.source_path,
            "checkpoint": training_result.best_checkpoint_path,
            "native_snapshot": str(native_snapshot),
            "event_log": str(event_path),
            "onnx_step_model": onnx_path,
        },
        physics={
            "pinn_enabled": constraint_bundle.enabled,
            "pinn_lambda": constraint_bundle.weight,
            "pinn_equations": constraint_bundle.equations,
            "constraint_residuals": physics_residuals,
            "constraint_details": physics_details,
            "constraint_warnings": constraint_bundle.warnings,
        },
        extra={
            "data_loader": "ParquetLoader",
            "source_artifact_id": artifact.artifact_id,
            "fmu_readiness": fmu_report,
            "stage_results": stage_results,
            "resumed_from_epoch": training_result.resumed_from_epoch,
            "resume_status": training_result.resume_status,
            "resume_source_job_id": training_result.resume_source_job_id,
        },
    )
    if lineage is not None:
        card.training["incremental"] = lineage
    if interval:
        card.training.update(checkpoint_interval_batches=interval, resume_granularity="completed_batch",
                             resumed_from_batch=training_result.resumed_from_batch)
    if assessment is not None:
        card.evaluation["candidate_assessment"] = assessment
    generator.save(card, runtime.workspace_path("card.json"))
    summary = {
        "track": "primary_blackbox",
        "native_snapshot": str(native_snapshot),
        "best_epoch": training_result.best_epoch,
        "best_val_loss": float(training_result.best_val_loss),
        "r2": float(metrics.r2),
        "onnx_step_model": onnx_path,
        "fmu_ready": bool(fmu_report and fmu_report.get("ok")),
        "fmu_p99_us": (fmu_report or {}).get("p99_us"),
        "pinn_enabled": constraint_bundle.enabled,
        "pinn_equations": constraint_bundle.equations,
        "constraint_details": physics_details,
        "constraint_residuals": physics_residuals,
        "constraint_warnings": constraint_bundle.warnings,
        "stage_results": stage_results,
        "resumed_from_epoch": training_result.resumed_from_epoch,
        "resume_status": training_result.resume_status,
        "resume_source_job_id": training_result.resume_source_job_id,
    }
    if interval:
        summary["resumed_from_batch"] = training_result.resumed_from_batch
    if lineage is not None:
        summary["incremental"] = lineage
    if assessment is not None:
        summary["candidate_assessment"] = assessment
    return NodeExecutionResult(
        metrics=stage_results[0]["metrics"],
        artifacts={
            key: value
            for key, value in {
                "checkpoint": training_result.best_checkpoint_path,
                "native_snapshot": str(native_snapshot),
                "onnx_step_model": onnx_path,
            }.items()
            if value
        },
        outputs={"summary": summary},
    )


def _export_graph_blackbox_onnx(model, cfg, device, *, simplify):
    from dsnnml.export.onnx_exporter import ONNXExportConfig, ONNXExporter

    exporter = ONNXExporter(
        ONNXExportConfig(
            opset=int(cfg.export.onnx.opset),
            simplify=simplify,
            export_training_model=False,
            device="cpu",
        )
    )
    output_path = Path(cfg.export.onnx.output_path)
    report = exporter.export(model.to("cpu"), output_path.parent)
    if Path(report.step_model_path).resolve() != output_path.resolve():
        raise ValueError("graph-native LSTM exporter returned an unexpected path")
    if device != "cpu":
        model.to(device)
    return report.step_model_path


def _graph_blackbox_fmu_readiness(onnx_path, cfg):
    from dsnnml.fmu.fmu_emulator import FMUEmulator, FMUEmulatorConfig
    from dsnnml.fmu.variable_spec import FMUVariable, FMUVariableSpec

    try:
        input_variables = cfg.model.primary.input_spec.variables
        output_variables = cfg.model.primary.output_spec.variables
        specification = FMUVariableSpec(
            inputs=[
                FMUVariable(variable.name, getattr(variable, "unit", ""))
                for variable in input_variables
            ],
            outputs=[
                FMUVariable(variable.name, getattr(variable, "unit", ""))
                for variable in output_variables
            ],
        )
        step_ms = float(getattr(cfg.export.fmu, "step_ms", 1) or 1)
        emulator = FMUEmulator(
            FMUEmulatorConfig(
                onnx_step_model_path=onnx_path,
                variable_spec=specification,
                step_size_ms=step_ms,
                device="cpu",
            )
        )
        emulator.instantiate()
        emulator.enter_initialization_mode()
        emulator.exit_initialization_mode()
        steps = 256
        for index in range(steps):
            if not emulator.do_step(
                index * step_ms / 1000.0,
                step_ms / 1000.0,
            ):
                emulator.terminate()
                return {"ok": False, "error": f"do_step failed at step {index}"}
        statistics = emulator.get_timing_stats()
        emulator.terminate()
        budget_us = step_ms * 1000.0
        p99 = statistics.get("p99_us")
        return {
            "ok": p99 is not None and p99 < budget_us,
            "p99_us": p99,
            "budget_us": budget_us,
            "headroom_ratio": statistics.get("headroom_ratio"),
            "steps": steps,
        }
    except Exception as exc:  # noqa: BLE001 - readiness is best effort
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
