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
        raise ProjectionEvaluationError(prefix + "_TIMEOUT", "POD计算超过30秒，子进程已终止。") from exc
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise ProjectionEvaluationError(prefix + "_INVALID", "POD制品、来源合同或隔离计算未通过，请核对来源与数值。") from exc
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
