"""Shared bounded CPU slot for POD and read-only online evidence; no source writes."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import BoundedSemaphore

_SLOT = BoundedSemaphore(1)
TIMEOUT_SECONDS = 30
MAX_JSON_BYTES = 2 * 1024 * 1024


class ProjectionEvaluationError(ValueError):
    def __init__(self, code, description_zh):
        super().__init__(description_zh)
        self.code = code
        self.description_zh = description_zh


def evaluate_isolated(projection, trajectory):
    return _execute({"projection": projection, "trajectory": trajectory}, "evaluation")


def build_isolated(source, basis, *, sample_period_seconds):
    return _execute({"source": source, "basis": basis, "sample_period_seconds": sample_period_seconds}, "build")


def identify_isolated(basis, training, evaluation, *, sample_period_seconds):
    return _execute({"basis": basis, "training": training, "evaluation": evaluation,
                     "sample_period_seconds": sample_period_seconds}, "identification")


def inspect_identification_isolated(basis, training, evaluation, *, sample_period_seconds):
    return _execute({"basis": basis, "training": training, "evaluation": evaluation,
                     "sample_period_seconds": sample_period_seconds}, "identification_inspection")


def verify_identification_isolated(artifact, basis, training, evaluation, *, sample_period_seconds):
    return _execute({"artifact": artifact, "basis": basis, "training": training, "evaluation": evaluation,
                     "sample_period_seconds": sample_period_seconds}, "identification_verification")


def verify_rbf_isolated(body):
    return _execute(body, "rbf_verification")


def verify_temporal_checkpoint_isolated(body):
    return _execute(body, "temporal_checkpoint_inspection")


def verify_temporal_lineage_isolated(body):
    return _execute(body, "temporal_lineage_inspection")


def verify_temporal_ready_isolated(body):
    return _execute(body, "temporal_ready_inspection")


def verify_rbf_batch_isolated(bodies):
    if type(bodies) is not list or not 1 <= len(bodies) <= 64:
        raise ValueError("RBF verification batch must contain 1 to 64 stages")
    return _execute({"bodies": bodies}, "rbf_batch_verification")


def inspect_projection_isolated(source, basis, trajectory, *, sample_period_seconds):
    return _execute({"source": source, "basis": basis, "trajectory": trajectory,
                     "sample_period_seconds": sample_period_seconds}, "projection_inspection")


def observe_isolated(body):
    return _execute(body, "online_observation")


def drift_isolated(body):
    return _execute(body, "online_drift")


def bind_cnn_drift_isolated(body):
    return _execute(body, "online_cnn_drift")


def map_cnn_isolated(body):
    return _execute(body, "online_cnn_mapping")


def _verified_identification(root, body, report):
    from dsnnml.models.reduction.pod_identification_artifact import load_identification_artifact
    from dsnnml.service.pod_projection_execution import _read, _reference

    if report.get("contract") != "pod-identification-execution-v1":
        raise ValueError("identification report contract")
    with (root / "identification.zip").open("rb") as stream:
        package = stream.read(16 * 1024 * 1024 + 1)
    model, manifest = load_identification_artifact(package, expected_sha256=report["artifact_sha256"])
    if (manifest["report"] != {key: value for key, value in report.items() if key != "artifact_sha256"}
            or model.sample_period_seconds != body["sample_period_seconds"]):
        raise ValueError("identification package/report mismatch")
    expected = [body["basis"]] + body["training"] + body["evaluation"]
    actual = [report["basis"]] + report["training"] + [item["source"] for item in report["evaluation"]]
    if len(expected) != len(actual):
        raise ValueError("identification source count")
    for index, (raw_ref, evidence) in enumerate(zip(expected, actual)):
        ref = _reference(raw_ref, "dataset", "npz")
        if evidence != {key: getattr(ref, key) for key in ("artifact_id", "version", "checksum", "metadata")}:
            raise ValueError("identification source identity")
        _read(ref, (8 if index == 0 else 32) * 1024 * 1024)
    return package, report


def _execute(body, operation):
    prefix = {"evaluation": "POD_EVALUATION", "build": "POD_BUILD", "identification": "POD_IDENTIFICATION",
              "identification_inspection": "POD_IDENTIFICATION_INSPECTION",
              "identification_verification": "POD_IDENTIFICATION_VERIFICATION",
              "rbf_verification": "RBF_ARTIFACT_VERIFICATION",
              "rbf_batch_verification": "RBF_ARTIFACT_VERIFICATION",
              "temporal_checkpoint_inspection": "TEMPORAL_CHECKPOINT_INSPECTION",
              "temporal_lineage_inspection": "TEMPORAL_LINEAGE_INSPECTION",
              "temporal_ready_inspection": "TEMPORAL_READY_INSPECTION",
              "projection_inspection": "POD_PROJECTION_INSPECTION",
              "online_observation": "ONLINE_OBSERVATION", "online_cnn_mapping": "ONLINE_CNN_MAPPING",
              "online_drift": "ONLINE_DRIFT", "online_cnn_drift": "ONLINE_CNN_DRIFT"}[operation]
    if not _SLOT.acquire(blocking=False):
        raise ProjectionEvaluationError(prefix + "_BUSY", "已有受控CPU构建或评估运行，请稍后重试。")
    try:
        request = json.dumps({"operation": operation, "body": body},
                             ensure_ascii=False, allow_nan=False).encode("utf-8")
        if len(request) > MAX_JSON_BYTES:
            raise ValueError("request size")
        body = json.loads(request)["body"]
        with tempfile.TemporaryDirectory(prefix="dsnnml-pod-evaluation-") as directory:
            root = Path(directory)
            (root / "request.json").write_bytes(request)
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       CUDA_VISIBLE_DEVICES="")
            command = [sys.executable, "-c",
                       "import onnx; from dsnnml.service.pod_projection_worker import main; main()", directory]
            completed = subprocess.run(command, timeout=TIMEOUT_SECONDS, check=False, env=env,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            if completed.returncode:
                raise ValueError("worker failed")
            with (root / "report.json").open("rb") as stream:
                raw = stream.read(MAX_JSON_BYTES + 1)
            if len(raw) > MAX_JSON_BYTES:
                raise ValueError("report size")
            report = json.loads(raw)
            if operation == "temporal_ready_inspection":
                from dsnnml.service.temporal_ready_observation import verify_report

                return verify_report(body, report)
            if operation == "temporal_lineage_inspection":
                from dsnnml.service.temporal_lineage_validation import verify_lineage_report

                return verify_lineage_report(body, report)
            if operation == "temporal_checkpoint_inspection":
                from dsnnml.service.temporal_checkpoint_validation import verify_worker_report

                return verify_worker_report(body, report)
            if operation == "rbf_batch_verification":
                from dsnnml.service.rbf_artifact_validation import verify_worker_report

                if (type(report) is not dict or set(report) != {"reports"}
                        or type(report["reports"]) is not list or len(report["reports"]) != len(body["bodies"])):
                    raise ValueError("RBF batch report cardinality invalid")
                return [verify_worker_report(item, value) for item, value in zip(body["bodies"], report["reports"])]
            if operation == "rbf_verification":
                from dsnnml.service.rbf_artifact_validation import verify_worker_report

                return verify_worker_report(body, report)
            if operation == "identification_verification":
                from dsnnml.service.pod_identification_state import verify_state_report

                return verify_state_report(body, report)
            if operation == "projection_inspection":
                from dsnnml.service.pod_projection_inspection import verify_projection_inspection

                return verify_projection_inspection(body, report)
            if operation == "identification_inspection":
                from dsnnml.service.pod_identification_inspection import verify_inspection_report

                return verify_inspection_report(body, report)
            if operation == "online_cnn_drift":
                from dsnnml.service.online_cnn_drift import verify_binding_report

                return verify_binding_report(body, report)
            if operation == "online_drift":
                from dsnnml.service.online_drift_worker import verify_report

                return verify_report(body, report)
            if operation == "online_cnn_mapping":
                from dsnnml.service.online_cnn_mapping import verify_mapping_report

                return verify_mapping_report(body, report)
            if operation == "online_observation":
                from dsnnml.service.online_observation_worker import verify_report

                return verify_report(body, report)
            if operation == "identification":
                return _verified_identification(root, body, report)
            if report.get("contract") != "pod-projection-" + operation + "-v1":
                raise ValueError("report contract")
            names = ("projection", "trajectory") if operation == "evaluation" else ("source", "basis")
            for name in names:
                ref = body[name]
                if report[name] != {key: ref[key] for key in ("artifact_id", "version", "checksum")}:
                    raise ValueError("report identity")
            if operation == "build":
                with (root / "projection.zip").open("rb") as stream:
                    package = stream.read(64 * 1024 * 1024 + 1)
                if (not 0 < len(package) <= 64 * 1024 * 1024
                        or hashlib.sha256(package).hexdigest() != report["artifact_sha256"]
                        or report["sample_period_seconds"] != body["sample_period_seconds"]
                        or report["training_performed"] is not False):
                    raise ValueError("build identity")
                return package, report
            return report
    except subprocess.TimeoutExpired as exc:
        message = "RBF只读核验超过30秒，子进程已终止。" if operation in {"rbf_verification", "rbf_batch_verification"} else "POD计算超过30秒，子进程已终止。"
        if operation in {"temporal_checkpoint_inspection", "temporal_lineage_inspection", "temporal_ready_inspection"}:
            message = "时序检查点只读核验超过30秒，子进程已终止；不授权恢复。"
        raise ProjectionEvaluationError(prefix + "_TIMEOUT", message) from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        message = "RBF制品、来源或隔离核验未通过，不授权恢复。" if operation in {"rbf_verification", "rbf_batch_verification"} else "POD制品、来源合同或隔离计算未通过，请核对来源与数值。"
        if operation in {"temporal_checkpoint_inspection", "temporal_lineage_inspection", "temporal_ready_inspection"}:
            message = "时序检查点、来源或隔离核验未通过；不授权恢复或重新训练。"
        raise ProjectionEvaluationError(prefix + "_INVALID", message) from exc
    finally:
        _SLOT.release()


def main():
    from dsnnml.service.pod_projection_execution import evaluate_pod_projection

    root = Path(sys.argv[1])
    with (root / "request.json").open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES + 1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError("request size")
    request = json.loads(raw)
    if request["operation"] == "evaluation":
        report = evaluate_pod_projection(**request["body"])
    elif request["operation"] == "build":
        from dsnnml.service.pod_projection_build import build_pod_projection

        package, report = build_pod_projection(**request["body"])
        (root / "projection.zip").write_bytes(package)
    elif request["operation"] == "identification":
        from dsnnml.service.pod_identification_execution import build_from_artifacts

        package, report = build_from_artifacts(**request["body"])
        (root / "identification.zip").write_bytes(package)
    elif request["operation"] == "identification_verification":
        from dsnnml.service.pod_identification_state import inspect_state

        report = inspect_state(request["body"])
    elif request["operation"] == "rbf_verification":
        from dsnnml.service.rbf_artifact_validation import inspect_artifacts

        report = inspect_artifacts(request["body"])
    elif request["operation"] == "temporal_checkpoint_inspection":
        from dsnnml.service.temporal_checkpoint_validation import inspect_worker_body

        report = inspect_worker_body(request["body"])
    elif request["operation"] == "temporal_lineage_inspection":
        from dsnnml.service.temporal_lineage_validation import inspect_lineage_worker

        report = inspect_lineage_worker(request["body"])
    elif request["operation"] == "temporal_ready_inspection":
        from dsnnml.service.temporal_ready_observation import inspect_worker

        report = inspect_worker(request["body"])
    elif request["operation"] == "rbf_batch_verification":
        from dsnnml.service.rbf_artifact_validation import inspect_artifacts

        bodies = request["body"]["bodies"]
        if type(bodies) is not list or not 1 <= len(bodies) <= 64:
            raise ValueError("RBF verification batch size invalid")
        report = {"reports": [inspect_artifacts(body) for body in bodies]}
    elif request["operation"] == "identification_inspection":
        from dsnnml.service.pod_identification_execution import (
            inspect_identification_from_artifacts,
        )

        report = inspect_identification_from_artifacts(**request["body"])
    elif request["operation"] == "projection_inspection":
        from dsnnml.service.pod_projection_inspection import inspect_projection_from_artifacts

        report = inspect_projection_from_artifacts(**request["body"])
    elif request["operation"] == "online_cnn_mapping":
        from dsnnml.service.online_cnn_mapping import verify_numeric_mapping

        report = verify_numeric_mapping(request["body"], workspace=root)
    elif request["operation"] == "online_cnn_drift":
        from dsnnml.service.online_cnn_drift import bind_cnn_drift

        report = bind_cnn_drift(**request["body"], workspace=root)
    elif request["operation"] == "online_drift":
        from dsnnml.service.online_drift import assess_drift_artifacts

        report = assess_drift_artifacts(**request["body"])
    elif request["operation"] == "online_observation":
        from dsnnml.service.online_observation import assess_observation_artifacts
        from dsnnml.training.online.incremental import IncrementalConfig

        body = request["body"]
        report = assess_observation_artifacts(body["model"], body["observations"], body.get("labels"),
            runtime_hours=body["runtime_hours"], config=IncrementalConfig(**body["policy"]))
    else:
        raise ValueError("unsupported operation")
    encoded = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(encoded) > MAX_JSON_BYTES:
        raise ValueError("report size")
    (root / "report.json").write_bytes(encoded)
