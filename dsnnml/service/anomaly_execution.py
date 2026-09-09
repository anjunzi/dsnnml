"""Train, calibrate, and deliver an offline bidirectional window detector."""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult

_DEFAULTS = {
    "d_model": 32,
    "n_heads": 4,
    "n_layers": 2,
    "ffn_dim": 64,
    "dropout": 0.1,
    "epochs": 20,
    "batch_size": 16,
    "lr": 0.001,
    "threshold_quantile": 0.99,
    "seed": 42,
}


def _parameters(context: NodeExecutionContext) -> dict[str, Any]:
    supplied = context.parameters
    unknown = set(supplied) - set(_DEFAULTS) - {"sensor_variables", "seq_len"}
    if unknown:
        raise ValueError("unknown anomaly parameters: " + ", ".join(sorted(unknown)))
    parameters = {**_DEFAULTS, **supplied}
    sensors = parameters.get("sensor_variables")
    if (
        not isinstance(sensors, list)
        or not sensors
        or not all(isinstance(name, str) and name.strip() for name in sensors)
    ):
        raise ValueError("sensor_variables must be a non-empty list of names")
    sensors = [name.strip() for name in sensors]
    if len(set(sensors)) != len(sensors):
        raise ValueError("sensor_variables must not contain duplicates")
    parameters["sensor_variables"] = sensors
    for name in (
        "seq_len",
        "d_model",
        "n_heads",
        "n_layers",
        "ffn_dim",
        "epochs",
        "batch_size",
        "seed",
    ):
        value = parameters.get(name)
        minimum = 2 if name == "seq_len" else 0 if name == "seed" else 1
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if parameters["seed"] > 2**64 - 1:
        raise ValueError("seed must be <= 2**64-1")
    if parameters["d_model"] % parameters["n_heads"]:
        raise ValueError("d_model must be divisible by n_heads")
    for name in ("dropout", "lr", "threshold_quantile"):
        value = parameters[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a finite number")
        try:
            value = float(value)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must be a finite number") from exc
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        parameters[name] = value
    if not 0 <= parameters["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    if parameters["lr"] <= 0:
        raise ValueError("lr must be greater than zero")
    if not 0 < parameters["threshold_quantile"] < 1:
        raise ValueError("threshold_quantile must be in (0, 1)")
    return parameters


def _cancel(context: NodeExecutionContext, safe_point: str) -> None:
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(safe_point)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(temporary, path)


def _classification_metrics(scores, labels, threshold: float) -> dict[str, float]:
    import numpy as np

    positive = labels == 1
    detected = scores > threshold
    tp = int(np.count_nonzero(detected & positive))
    fp = int(np.count_nonzero(detected & ~positive))
    n_positive = int(np.count_nonzero(positive))
    n_negative = len(labels) - n_positive
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / n_positive
    # Mann-Whitney ROC AUC with average ranks for tied scores; O(N log N).
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    _, starts, counts = np.unique(ordered, return_index=True, return_counts=True)
    ranks = np.repeat(starts + (counts + 1) / 2.0, counts)
    positive_rank_sum = float(ranks[positive[order]].sum())
    auc = (positive_rank_sum - n_positive * (n_positive + 1) / 2.0) / (n_positive * n_negative)
    return {
        "roc_auc": auc,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": fp / n_negative,
    }


def execute_transformer_anomaly(context: NodeExecutionContext) -> NodeExecutionResult:
    """Train only normal training windows, calibrate separately, then evaluate test."""
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from dsnnml.models.transformer_anomaly import (
        TransformerAnomalyConfig,
        TransformerAnomalyDetector,
    )
    from dsnnml.training.anomaly_data import load_anomaly_dataset
    from dsnnml.training.logger import TrainingLogger

    if context.component != "TransformerAnomalyDetector" or context.runtime is None:
        raise ValueError("TransformerAnomalyDetector requires its node runtime resources")
    if set(context.inputs) != {"training_data"}:
        raise ValueError("TransformerAnomalyDetector requires exactly one training_data input")
    parameters = _parameters(context)
    runtime = context.runtime
    if runtime.metadata.get("overrides"):
        raise ValueError("anomaly v1 does not support runtime overrides; use recipe parameters")
    workspace = runtime.local_workspace()
    artifact = context.inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {
        "npz",
        "application/x-npz",
    }:
        raise ValueError("anomaly training_data format must be npz")
    if artifact.metadata.get("contract_id", "window-anomaly-v1") != "window-anomaly-v1":
        raise ValueError("anomaly training_data contract_id must be window-anomaly-v1")
    source_path = artifact.local_path()
    if source_path is None or not source_path.is_file() or source_path.suffix.lower() != ".npz":
        raise ValueError("anomaly training_data must be one local NPZ file")
    _cancel(context, "anomaly_before_training")
    data = load_anomaly_dataset(source_path, parameters)
    if data.seq_len != parameters["seq_len"] or data.n_sensors != len(
        parameters["sensor_variables"]
    ):
        raise ValueError("seq_len/sensor_variables do not match anomaly window dimensions")
    device = torch.device(runtime.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("anomaly training supports cpu or cuda devices")

    train64 = data.train_windows.astype(np.float64)
    mean = torch.as_tensor(train64.mean(axis=(0, 1)), dtype=torch.float32)
    std = train64.std(axis=(0, 1), ddof=0)
    scale = torch.as_tensor(np.where(std < 1e-6, 1.0, std), dtype=torch.float32)

    def normalized(values):
        result = (torch.as_tensor(values, dtype=torch.float32) - mean) / scale
        if not torch.isfinite(result).all():
            raise ValueError("normalized anomaly windows contain non-finite values")
        return result

    train = normalized(data.train_windows)
    torch.manual_seed(parameters["seed"])
    config = TransformerAnomalyConfig(
        n_sensors=data.n_sensors,
        d_model=parameters["d_model"],
        n_heads=parameters["n_heads"],
        n_layers=parameters["n_layers"],
        ffn_dim=parameters["ffn_dim"],
        max_len=data.seq_len,
        dropout=parameters["dropout"],
    )
    model = TransformerAnomalyDetector(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
    generator = torch.Generator().manual_seed(parameters["seed"])
    loader = DataLoader(
        TensorDataset(train), batch_size=parameters["batch_size"], shuffle=True, generator=generator
    )
    history = []
    with TrainingLogger(
        workspace / "events.jsonl",
        job_id=runtime.run_id,
        subject_id=runtime.run_id,
        mode="a",
        context={
            "stage_id": context.stage_id,
            "node_id": context.node_id,
            "component": context.component,
        },
    ) as log:
        log.run_start(
            epochs=parameters["epochs"],
            lr=parameters["lr"],
            device=str(device),
            num_params=sum(item.numel() for item in model.parameters()),
            output_variables=["anomaly_score", "is_anomaly"],
            training_mode="fixed_epochs_normal_windows",
            resume_supported=False,
        )
        for epoch in range(1, parameters["epochs"] + 1):
            _cancel(context, "anomaly_epoch")
            model.train()
            total_loss = 0.0
            for (batch,) in loader:
                _cancel(context, "anomaly_batch")
                batch = batch.to(device)
                optimizer.zero_grad()
                loss = (model(batch) - batch).square().mean()
                if not torch.isfinite(loss):
                    raise ValueError("anomaly training loss became non-finite")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(batch)
            record = {"epoch": epoch, "train_loss": total_loss / len(train), "lr": parameters["lr"]}
            history.append(record)
            log.epoch(record)
        # This is a fixed-epoch fit: neither calibration nor test chooses weights.
        log.run_end(
            best_epoch=parameters["epochs"],
            best_val_loss=None,
            stopped_early=False,
            model_selection="final_epoch",
            validation_used=False,
        )

    _cancel(context, "anomaly_before_calibration")
    model = model.cpu().eval()

    def scores_for(values, safe_point):
        values = normalized(values)
        scores = []
        with torch.no_grad():
            for start in range(0, len(values), parameters["batch_size"]):
                _cancel(context, safe_point)
                scores.append(
                    model.anomaly_score(values[start : start + parameters["batch_size"]]).numpy()
                )
        scores = np.concatenate(scores)
        if not np.isfinite(scores).all():
            raise ValueError("anomaly reconstruction scores became non-finite")
        return scores

    calibration_scores = scores_for(data.calibration_windows, "anomaly_calibration")
    threshold = float(np.float32(np.quantile(calibration_scores, parameters["threshold_quantile"])))
    test_scores = scores_for(data.test_windows, "anomaly_test")
    _cancel(context, "anomaly_before_export")

    class WindowDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.detector = model
            self.register_buffer("mean", mean)
            self.register_buffer("scale", scale)
            self.register_buffer("threshold", torch.tensor(threshold, dtype=torch.float32))

        def forward(self, windows):
            windows = windows.reshape(-1, data.seq_len, data.n_sensors)
            values = (windows - self.mean) / self.scale
            scores = self.detector.anomaly_score(values)
            return torch.stack((scores, (scores > self.threshold).to(scores.dtype)), dim=1)

    model_path = runtime.workspace_path("onnx/blackbox_step.onnx")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_model = model_path.with_name(f".{model_path.name}.{uuid.uuid4().hex}.tmp")
    # Keep gradient mode enabled during tracing to avoid the eval-only fused
    # Transformer kernel, which the legacy ONNX exporter cannot represent.
    with torch.enable_grad():
        torch.onnx.export(
            WindowDetector().eval(),
            torch.zeros(1, data.seq_len * data.n_sensors),
            str(temporary_model),
            input_names=["windows"],
            output_names=["anomaly_results"],
            dynamic_axes={"windows": {0: "batch"}, "anomaly_results": {0: "batch"}},
            opset_version=17,
        )
    import onnxruntime as ort

    session = ort.InferenceSession(str(temporary_model), providers=["CPUExecutionProvider"])
    delivered_scores = []
    for start in range(0, len(data.test_windows), parameters["batch_size"]):
        _cancel(context, "anomaly_onnx_validation")
        batch = data.test_windows[start : start + parameters["batch_size"]]
        result = session.run(None, {"windows": batch.reshape(len(batch), -1)})[0]
        if result.shape != (len(batch), 2) or not np.isfinite(result).all():
            raise ValueError("exported anomaly model returned invalid outputs")
        if not np.allclose(
            result[:, 0], test_scores[start : start + len(batch)], rtol=1e-4, atol=1e-5
        ):
            raise ValueError("exported anomaly scores do not match the trained model")
        if not np.array_equal(result[:, 1], result[:, 0] > threshold):
            raise ValueError("exported anomaly decisions do not match the calibrated threshold")
        delivered_scores.append(result[:, 0])
    test_scores = np.concatenate(delivered_scores)
    metrics = _classification_metrics(test_scores, data.test_labels, threshold)
    _cancel(context, "anomaly_after_export")
    os.replace(temporary_model, model_path)
    artifact_dir = workspace / "anomaly"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = artifact_dir / "transformer_anomaly.pt"
    torch.save(
        {
            "schema_version": "1.0",
            "component": context.component,
            "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "config": vars(config),
            "parameters": parameters,
            "state_dict": model.state_dict(),
            "normalization_mean": mean,
            "normalization_scale": scale,
            "threshold": threshold,
            "resume_supported": False,
        },
        checkpoint_path,
    )

    split_sizes = {
        "train": len(data.train_windows),
        "calibration": len(data.calibration_windows),
        "test": len(data.test_windows),
    }
    normalization = {
        "applied": True,
        "source": "train_windows_only",
        "axes": ["window", "time"],
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "std_ddof": 0,
        "near_zero_rule": "population std < 1e-6 uses scale=1",
    }
    calibration = {
        "source": "calibration_windows_only",
        "sample_count": split_sizes["calibration"],
        "normal_windows_required": True,
        "threshold": threshold,
        "quantile": parameters["threshold_quantile"],
        "quantile_method": "linear",
        "comparison": "score > threshold",
        "score": "whole-window MSE in standardized sensor space; not a probability",
        "scores": calibration_scores.tolist(),
    }
    evaluation = {
        "source": "test_windows_only",
        "sample_count": split_sizes["test"],
        "runtime": "onnxruntime_cpu",
        "onnx_score_parity": {"rtol": 1e-4, "atol": 1e-5, "passed": True},
        "summary": metrics,
        "per_variable": {},
        "granularity": "window",
        "scores": test_scores.tolist(),
        "labels": data.test_labels.tolist(),
    }
    report_path = artifact_dir / "report.json"
    _write_json(
        report_path,
        {
            "schema_version": "1.0",
            "component": context.component,
            "source_artifact": artifact.to_dict(),
            "parameters": parameters,
            "split_sizes": split_sizes,
            "normalization": normalization,
            "calibration": calibration,
            "evaluation": evaluation,
        },
    )
    base_card_path = artifact_dir / "card.json"
    artifacts = {
        "onnx_step_model": str(model_path),
        "checkpoint": str(checkpoint_path),
        "report": str(report_path),
    }
    card = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "job_id": runtime.run_id,
        "subject_id": runtime.run_id,
        "subject_name": "Offline Transformer window anomaly detection",
        "architecture": context.component,
        "framework": f"PyTorch {torch.__version__}",
        "num_params": sum(item.numel() for item in model.parameters()),
        "input_variables": parameters["sensor_variables"],
        "output_variables": ["anomaly_score", "is_anomaly"],
        "normalization": normalization,
        "training": {
            "mode": "fixed_epochs_normal_windows",
            "epochs": parameters["epochs"],
            "history": history,
            "split_sizes": split_sizes,
            "device": str(device),
            "resume_supported": False,
            "seed": parameters["seed"],
        },
        "evaluation": {
            name: value for name, value in evaluation.items() if name not in {"scores", "labels"}
        },
        "physics": {"enabled": False},
        "artifacts": artifacts,
        "extra": {
            "delivery_type": "offline_anomaly_detector",
            "calibration": {name: value for name, value in calibration.items() if name != "scores"},
            "seq_len": data.seq_len,
            "n_sensors": data.n_sensors,
            "input_dim": data.seq_len * data.n_sensors,
            "output_dim": 2,
            "window_layout": "time-major, sensor-minor",
            "bidirectional": True,
            "causal": False,
            "fmu_supported": False,
            "realtime_1ms_guarantee": False,
            "runtime_metadata": dict(runtime.metadata),
            "limitations": [
                "Normal train/calibration data and disjoint trajectories must be supplied by the producer.",
                "Synthetic test success does not establish engineering detection accuracy.",
                "No epoch resume or online window accumulation in v1.",
            ],
        },
    }
    _write_json(base_card_path, card)
    shutil.copyfile(base_card_path, workspace / "card.json")
    summary = {
        **metrics,
        "component": context.component,
        "delivery_type": "offline_anomaly_detector",
        "onnx_step_model": str(model_path),
        "threshold": threshold,
        "seq_len": data.seq_len,
        "n_sensors": data.n_sensors,
        "split_sizes": split_sizes,
        "sample_count": split_sizes["test"],
        "dataset_version": artifact.metadata.get("dataset_version", artifact.version),
        "stages": [
            {
                "stage_id": context.stage_id,
                "node_id": context.node_id,
                "component": context.component,
                "status": "succeeded",
                "metrics": metrics,
            }
        ],
    }
    return NodeExecutionResult(
        metrics=metrics,
        artifacts={
            "model": str(model_path),
            "checkpoint": str(checkpoint_path),
            "report": str(report_path),
            "base_card": str(base_card_path),
        },
        output_artifacts={
            "anomaly_scores": ArtifactRef.from_local_file(
                f"{runtime.run_id}:{context.node_id}:anomaly_scores",
                model_path,
                kind="model",
                format="onnx",
                metadata={
                    "component": context.component,
                    "seq_len": data.seq_len,
                    "sensor_variables": parameters["sensor_variables"],
                    "threshold": threshold,
                },
            )
        },
        outputs={"summary": summary},
    )
