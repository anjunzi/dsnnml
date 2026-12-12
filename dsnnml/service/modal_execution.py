"""CPU modal node executor shared by admitted orders and isolated workers."""

import json
import os
import uuid

import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.modal_parameters import validate_modal_parameters
from dsnnml.export.modal_exporter import export_modal_onnx
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.modal_dataset import load_modal_dataset, train_modal_dataset
from dsnnml.service.modal_snapshot import save_modal_snapshot
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.training.logger import TrainingLogger
from dsnnml.training.modal_data import prepare_modal_partitions
from dsnnml.training.modal_training import _validate_config
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import TrainerConfig


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def execute_modal_compensator(context):
    if context.component != "ModalTruncationCompensator" or context.runtime is None:
        raise ValueError("modal executor requires owned runtime")
    if set(context.inputs) != {"training_data"}:
        raise ValueError("modal executor requires exactly training_data")
    if context.envelope is not None and (
        context.envelope.input_ports != ("training_data",)
        or context.envelope.output_ports != ("high_coefficients",)
    ):
        raise ValueError("modal executor requires training_data -> high_coefficients ports")
    runtime = context.runtime
    if runtime.device != "cpu" or "overrides" in runtime.metadata:
        raise ValueError("modal executor requires cpu and graph-owned parameters")
    parameters = validate_modal_parameters(context.parameters)
    n_low = parameters.pop("n_low")
    hidden, seed, batch_size = (parameters.pop(key) for key in ("hidden", "seed", "batch_size"))
    def check():
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested("modal_execution")
    check()
    root = runtime.workspace_path("modal")
    config = TrainerConfig(checkpoint_dir=str(root / "checkpoints"), device="cpu", **parameters)
    _validate_config(config)
    artifact = context.inputs["training_data"].to_dict()
    pod, snapshots, rows, evidence = load_modal_dataset(artifact, n_low=n_low)
    config.output_variables = ["mode_" + str(i) for i in range(n_low, pod.basis.shape[1])]
    store = RunCheckpointStore(root / "in_progress", component=context.component, node_id=context.node_id,
                               execution_fingerprint=context.execution_fingerprint, run_id=runtime.run_id,
                               write_guard=require_independent_path, read_guard=require_independent_path)
    source_id = runtime.metadata.get("resume_source_run_id") or ""
    source_root = runtime.sibling_workspace(source_id) / "modal/in_progress" if source_id else None
    if store.manifest_path.exists():
        source_id, source_root = runtime.run_id, store.root
    with TrainingLogger(runtime.workspace_path("events.jsonl"), job_id=runtime.run_id,
                        subject_id=runtime.run_id, mode="a",
                        context={"component": context.component, "node_id": context.node_id,
                                 "stage_id": context.stage_id, "phase": "training"}) as event_log:
        model, result, fingerprint = train_modal_dataset(artifact, n_low=n_low, config=config, hidden=hidden,
            seed=seed, batch_size=batch_size, resume_store=store, resume_source_root=source_root,
            resume_source_job_id=source_id, require_resume=bool(source_id),
            cancellation_token=context.cancellation_token, event_logger=event_log)
    if fingerprint["source"] != evidence:
        raise ValueError("modal source changed between preparation and training")
    partitions, _ = prepare_modal_partitions(pod, snapshots, n_low=n_low, **rows)
    check()
    snapshot = save_modal_snapshot(root / "modal.pt", model, fingerprint, check=check)
    path = runtime.workspace_path("onnx/blackbox_step.onnx")
    export = export_modal_onnx(path, model, fingerprint, partitions["validation"][0][:256], check=check)
    model.eval()
    squared_error, target_energy, count = 0., 0., 0
    with torch.no_grad():
        x, y = partitions["holdout"]
        for start in range(0, len(x), 256):
            check()
            predicted = model(x[start:start + 256]).double()
            target = y[start:start + 256].double()
            if not torch.isfinite(predicted).all():
                raise ValueError("nonfinite modal holdout output")
            squared_error += (predicted - target).square().sum().item()
            target_energy += target.square().sum().item()
            count += target.numel()
    evaluation = dict(source="holdout_rows", sample_count=len(x), coefficient_mse=squared_error / count,
        zero_prediction_mse=target_energy / count,
        recovered_energy_fraction=1 - squared_error / target_energy if target_energy > 0 else None,
        physical_stability_verified=False, pod_fit_partition_verified=False)
    report_path = root / "report.json"
    _write_json(report_path, dict(component=context.component, training_fingerprint=fingerprint,
                                 history=result.history, evaluation=evaluation, export=export))
    check()
    summary = dict(training_performed=True, component=context.component, epochs_completed=len(result.history),
        best_epoch=result.best_epoch, best_val_loss=result.best_val_loss, native_snapshot=str(snapshot),
        resumed_from_epoch=result.resumed_from_epoch, resume_source_job_id=result.resume_source_job_id,
        dataset_fingerprint=fingerprint, export=export, evaluation=evaluation, checkpoint_cleanup_deferred=True)
    card = dict(schema_version="1.0", job_id=runtime.run_id, subject_id=runtime.run_id,
        subject_name="POD模态截断系数补偿", architecture=context.component,
        input_variables=["mode_" + str(i) for i in range(n_low)], output_variables=config.output_variables,
        num_params=sum(p.numel() for p in model.parameters()),
        training=dict(device="cpu", epochs=config.epochs, history=result.history, seed=seed,
                      resumed_from_epoch=result.resumed_from_epoch, resume_source_job_id=result.resume_source_job_id),
        evaluation=evaluation, physics={"enabled": False},
        artifacts=dict(onnx_step_model=str(path), native_snapshot=str(snapshot), report=str(report_path)),
        source=fingerprint["source"], limitations_zh=["仅预测高阶系数，不包含全场重建。",
            "留出行独立不证明POD拟合无泄漏；不保证误差改善或物理稳定。"])
    base_card = root / "card.json"
    _write_json(base_card, card)
    _write_json(runtime.workspace_path("card.json"), card)
    check()
    return NodeExecutionResult(metrics={"best_val_loss": result.best_val_loss, "coefficient_mse": evaluation["coefficient_mse"]},
        artifacts={"model": str(path), "native_snapshot": str(snapshot), "report": str(report_path), "base_card": str(base_card)},
        output_artifacts={"high_coefficients": ArtifactRef.from_local_file(
            runtime.run_id + ":" + context.node_id + ":high_coefficients", path, kind="model", format="onnx",
            metadata={"contract_id": "modal-coefficients-v1", "n_low": model.n_low, "n_high": model.n_high})},
        outputs={"summary": summary})
