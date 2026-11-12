"""Internal sampled-identification node; graph admission is a separate step."""

import json
import os
import tempfile
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.pod_identification_ports import identification_ports
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.pod_identification_execution import build_from_artifacts


def execute_pod_identification(context):
    if (context.component != "PODIdentification" or context.runtime is None or context.runtime.device != "cpu"
            or set(context.parameters) != {"sample_period_seconds"}):
        raise ValueError("PODIdentification要求CPU及显式采样周期，不接受神经网络训练参数。")
    groups = identification_ports(context.inputs)

    def cancel(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)

    cancel("pod_identification_before_fit")
    workspace = context.runtime.local_workspace()
    target = context.runtime.workspace_path("pod_identification")
    if target.exists():
        raise ValueError("辨识产物已存在，不覆盖旧产物。")
    raw, report = build_from_artifacts(context.inputs["basis"].to_dict(),
        [context.inputs[name].to_dict() for name in groups["training"]],
        [context.inputs[name].to_dict() for name in groups["evaluation"]],
        sample_period_seconds=context.parameters["sample_period_seconds"])
    cancel("pod_identification_after_fit")
    artifact = ArtifactRef(artifact_id=context.runtime.run_id + "-identification",
        uri=(target / "identification.zip").as_uri(), kind="model", format="zip", version="1.0",
        checksum="sha256:" + report["artifact_sha256"], metadata={"contract_id": "pod-identified-discrete-v1"})
    paths = {"bundle": str(target / "identification.zip"), "card": str(target / "card.json"),
             "report": str(target / "report.json")}
    evaluations = [item["metrics"] for item in report["evaluation"]]
    relative = [value for item in evaluations for value in item["output_error"]["relative_l2_per_coordinate"]]
    metrics = {"evaluation_trajectory_count": len(evaluations)}
    if all(value is not None for value in relative):
        metrics["max_output_relative_l2"] = max(relative)
    per_variable = {}
    for axis, error in (("states", "state_error"), ("outputs", "output_error")):
        for index, coordinate in enumerate(report["coordinates"][axis]):
            per_variable[axis + "/" + coordinate["name"]] = {"unit": coordinate["unit"],
                "rmse": max(item[error]["rmse_per_coordinate"][index] for item in evaluations),
                "max_error": max(item[error]["max_abs_per_coordinate"][index] for item in evaluations)}
    card = {"schema_version": "1.0", "job_id": context.runtime.run_id, "subject_id": context.runtime.run_id,
        "subject_name": "POD sampled identification", "architecture": "PODIdentification",
        "input_variables": [item["name"] for item in report["coordinates"]["controls"]],
        "output_variables": [item["name"] for item in report["coordinates"]["outputs"]],
        "normalization": {"applied": False},
        "training": {"mode": "discrete_affine_least_squares", "training_performed": True,
                     "optimizer_used": False, "basis_fitted": False, "fit_report": report["fit"]},
        "evaluation": {"summary": metrics, "per_variable": per_variable,
                       "aggregation": "maximum_over_evaluation_trajectories", "report": report},
        "physics": {"enabled": False},
        "artifacts": {"reduction_bundle": paths["bundle"], "report": paths["report"], "onnx_step_model": None},
        "extra": {"delivery_type": "pod_identification_bundle",
                  "description_zh": "固定基底离散辨识；逐坐标取验收轨迹最大误差，不保证稳定性或业务达标。"}}
    with tempfile.TemporaryDirectory(prefix=".pod-identification-stage-", dir=str(workspace)) as directory:
        stage = Path(directory)
        entries = {"identification.zip": raw, "card.json": json.dumps(card, ensure_ascii=False, allow_nan=False).encode(),
                   "report.json": json.dumps(report, ensure_ascii=False, allow_nan=False).encode()}
        for name, data in entries.items():
            with (stage / name).open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
        cancel("pod_identification_before_publish")
        os.rename(str(stage), str(target))
    return NodeExecutionResult(metrics=metrics, artifacts=paths, output_artifacts={"identification": artifact},
        outputs={"summary": {**metrics, "component": "PODIdentification", "bundle": paths["bundle"],
                             "delivery_type": "pod_identification_bundle"},
                 "stage_state": {"schema_version": "1.0", "component": "PODIdentification",
                    "execution_fingerprint": context.execution_fingerprint, "artifact_sha256": report["artifact_sha256"]}})
