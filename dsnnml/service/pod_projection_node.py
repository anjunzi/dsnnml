"""POD projection node implementation for admitted standalone CPU orders.

Runs inside the existing node execution boundary, not a second job system.
Local retry may rebuild; owned S3 retry strictly imports a completed stage in
the stage store before this executor is entered. Neither path trains a model.
"""

import json
import os
import tempfile
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.pod_projection_build import build_pod_projection
from dsnnml.service.pod_projection_execution import evaluate_pod_projection


def execute_pod_projection(context):
    if (context.component != "PODProjection" or context.runtime is None or context.runtime.device != "cpu"
            or set(context.inputs) != {"source", "basis", "trajectory"}
            or set(context.parameters) != {"sample_period_seconds"}):
        raise ValueError("PODProjection节点要求CPU、源/基底/验收轨迹三输入及显式周期。")

    def cancel(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)

    cancel("pod_projection_before_build")
    workspace = context.runtime.local_workspace()
    target = context.runtime.workspace_path("pod_projection")
    if target.exists():
        raise ValueError("PODProjection产物目录已存在，不覆盖旧产物。")
    raw, provenance = build_pod_projection(context.inputs["source"].to_dict(), context.inputs["basis"].to_dict(),
                                           sample_period_seconds=context.parameters["sample_period_seconds"])
    cancel("pod_projection_after_build")
    with tempfile.TemporaryDirectory(prefix=".pod-stage-", dir=str(workspace)) as temporary:
        stage = Path(temporary)
        package_path = stage / "projection.zip"
        with package_path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        artifact = ArtifactRef.from_local_file(context.runtime.run_id + "-projection", package_path,
            kind="model", format="zip", metadata={"contract_id": "pod-source-projection-v1"})
        report = evaluate_pod_projection(artifact.to_dict(), context.inputs["trajectory"].to_dict())
        # Replace the staging URI with the immutable published path.
        final_artifact = ArtifactRef(artifact_id=artifact.artifact_id, uri=(target / "projection.zip").as_uri(),
            kind="model", format="zip", version=artifact.version, checksum=artifact.checksum, metadata=artifact.metadata)
        paths = {"bundle": str(target / "projection.zip"), "card": str(target / "card.json"),
                 "report": str(target / "report.json"), "provenance": str(target / "provenance.json")}
        per_variable = {}
        for group, error in (("states", "state_error"), ("outputs", "output_error")):
            for index, coordinate in enumerate(report["coordinates"][group]):
                per_variable[group + "/" + coordinate["name"]] = {
                    "unit": coordinate["unit"], "rmse": report["metrics"][error]["rmse_per_coordinate"][index],
                    "max_error": report["metrics"][error]["max_abs_per_coordinate"][index]}
        metrics = {"trajectory_intervals": report["metrics"]["interval_count"]}
        relative = report["metrics"]["output_error"]["relative_l2_per_coordinate"]
        if all(value is not None for value in relative):
            metrics["max_output_relative_l2"] = max(relative)
        card = {"schema_version": "1.0", "job_id": context.runtime.run_id,
                "subject_id": context.runtime.run_id, "subject_name": "POD source projection",
                "architecture": "PODProjection", "num_params": 0,
                "input_variables": [v["name"] for v in report["coordinates"]["controls"]],
                "output_variables": [v["name"] for v in report["coordinates"]["outputs"]],
                "normalization": {"applied": False},
                "training": {"mode": "source_operator_projection", "training_performed": False},
                "evaluation": {"summary": metrics, "per_variable": per_variable,
                               "scope": "supplied_trajectory_only", "report": report},
                "physics": {"enabled": False},
                "artifacts": {"reduction_bundle": paths["bundle"], "report": paths["report"],
                              "onnx_step_model": None},
                "extra": {"delivery_type": "pod_projection_bundle", "provenance": provenance,
                          "description_zh": "固定源算子投影及所给轨迹评估；无训练，不保证业务精度或稳定性。"}}
        for name, value in (("card.json", card), ("report.json", report), ("provenance.json", provenance)):
            with (stage / name).open("xb") as stream:
                stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
        cancel("pod_projection_before_publish")
        os.rename(str(stage), str(target))
    return NodeExecutionResult(metrics=metrics, artifacts=paths, output_artifacts={"projection": final_artifact},
        outputs={"summary": {**metrics, "component": "PODProjection", "bundle": paths["bundle"],
                             "delivery_type": "pod_projection_bundle"},
                 "stage_state": {"schema_version": "1.0", "component": "PODProjection",
                                 "execution_fingerprint": context.execution_fingerprint,
                                 "projection_sha256": provenance["artifact_sha256"]}})
