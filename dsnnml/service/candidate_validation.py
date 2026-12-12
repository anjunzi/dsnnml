"""Read-only candidate file checks in a timed, single-concurrency child process.

Process separation is not an OS security sandbox or a hard RSS quota. Only
service-owned snapshots and externally materialized local datasets are accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace

TIMEOUT_SECONDS = 45
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_DATASET_BYTES = 256 * 1024 * 1024
_SLOT = threading.BoundedSemaphore(1)


def _report(job_id, assessment_requested=False):
    return {"schema_version": "1.0", "job_id": job_id, "eligible": False,
            "submission_status": "not_evaluated",
            "check_scope": "candidate_files_and_configuration", "checked": [],
            "pending_checks": ["device_capacity", "onnx_execution", "assessment_data_execution",
                               "training_and_quality", "data_provenance_and_release_approval"],
            "observed_hashes": {}, "resolved_device": None, "issues": [],
            "assessment_status": "not_checked" if assessment_requested else "not_requested",
            "assessment_files": {}}


def _issue(report, code, description):
    report["eligible"] = False
    report["issues"] = [{"code": code, "description_zh": description}]
    return report


def candidate_validation_report(parent, order_path, model_path, body, *, authority_check=None, read_guard=None):
    """No job admission, dataset downloads, model execution or parent mutations."""
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.service.candidate_parent import CandidateParentError, inspect_candidate_parent

    report = _report(parent["job_id"], body.get("assessment") is not None)
    guard = read_guard or require_independent_path
    observed_paths = set()

    def check(path):
        guard(path)
        observed_paths.add(path)

    if not _SLOT.acquire(blocking=False):
        return _issue(report, "CANDIDATE_VALIDATION_BUSY", "已有候选预检在执行，请稍后重试。")
    try:
        if authority_check is not None:
            authority_check()
        identity = {key: parent[key] for key in ("job_id", "status")}
        identity["device"] = parent.get("device", "cpu")
        # Service-owned observation only, never fields copied from request body.
        # Joint candidate parents need these to cross-check their saved order;
        # the subprocess cannot replace the surrounding SQLite authority guard.
        for key in ("order_id", "delivery_options", "internal_execution_contract"):
            if key in parent:
                identity[key] = parent[key]
        request = json.dumps({"parent": identity, "order_path": str(order_path.absolute()),
                              "model_path": str(model_path.absolute()), "body": body}).encode("utf-8")
        if len(request) > MAX_REQUEST_BYTES:
            return _issue(report, "CANDIDATE_VALIDATION_TOO_LARGE", "预检请求超过 8 MiB 上限。")
        # Decode URI metadata only: reject protected inputs before the numerical
        # child or any checksum/data read. This is not a continuous file lease.
        artifacts = [body.get("artifact")]
        assessment = body.get("assessment") or {}
        artifacts.extend(assessment.get(role) for role in ("retention_data", "adaptation_data"))
        artifacts.append((body.get("cnn_ewc") or {}).get("old_training_data"))
        for raw in artifacts:
            if raw is not None:
                local = ArtifactRef.from_value(raw).local_uri_path()
                if local is not None:
                    check(local)
        inspect_candidate_parent(parent, order_path, model_path, allow_joint_preview=True, read_guard=check)
        with tempfile.TemporaryDirectory(prefix="dsnnml-candidate-validation-") as directory:
            output = Path(directory) / "report.json"
            completed = subprocess.run(
                [sys.executable, "-m", "dsnnml.service.candidate_validation", str(output)],
                input=request, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=TIMEOUT_SECONDS, check=False,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            )
            if completed.returncode != 0 or not output.is_file():
                return _issue(report, "CANDIDATE_VALIDATION_FAILED", "预检进程未正常完成，未判定通过。")
            with output.open("rb") as stream:
                raw = stream.read(64 * 1024 + 1)
            if len(raw) > 64 * 1024:
                raise ValueError("oversized validation report")
            from dsnnml.service.schemas import CandidateValidation

            result = CandidateValidation(**json.loads(raw))
            if result.job_id != parent["job_id"] or (result.eligible and result.issues):
                raise ValueError("inconsistent validation report")
            if (result.eligible and body.get("assessment") is not None
                    and result.assessment_status != "files_validated"):
                raise ValueError("assessment file validation is incomplete")
            if result.assessment_status == "files_validated" and set(result.assessment_files) != {"retention_data", "adaptation_data"}:
                raise ValueError("assessment roles are incomplete")
            if result.eligible and body.get("cnn_ewc") is not None and "ewc_parent_train_data" not in result.checked:
                raise ValueError("EWC data validation is incomplete")
            if authority_check is not None:
                authority_check(force=result.submission_status == "not_available")
            for path in observed_paths:
                guard(path)
            return result.model_dump()
    except CandidateParentError as exc:
        report["submission_status"] = "not_available"
        return _issue(report, exc.code, exc.message_zh)
    except subprocess.TimeoutExpired:
        # subprocess.run kills and joins the direct child before raising.
        return _issue(report, "CANDIDATE_VALIDATION_TIMEOUT", f"预检超过 {TIMEOUT_SECONDS:g} 秒，已终止；请检查文件规模或服务负载。")
    except (OSError, TypeError, ValueError):
        return _issue(report, "CANDIDATE_VALIDATION_FAILED", "无法完成预检或清理临时文件，未判定通过。")
    finally:
        _SLOT.release()


def _digest(path):
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(block)
            if size > MAX_DATASET_BYTES:
                raise ValueError("dataset file exceeds preview limit")
            digest.update(block)
    return digest.hexdigest()


def _validate(request, workspace):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.candidate_parent import (
        CandidateParentError,
        candidate_recipe,
        inspect_candidate_parent,
    )
    from dsnnml.service.cnn_execution import _parameters
    from dsnnml.service.cnn_incremental import validate_parent_snapshot
    from dsnnml.service.compute_device import ComputeDeviceError, ComputeDeviceRuntime
    from dsnnml.service.parent_snapshot import read_pinned_snapshot
    from dsnnml.service.schemas import IncrementalCandidateSubmit
    from dsnnml.training.cnn_data import CnnDatasetError, open_cnn_dataset

    parent = request["parent"]
    report = _report(parent["job_id"], request["body"].get("assessment") is not None)
    code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选参数或模型图不满足对应算法的候选规则。"
    try:
        order_path, model_path = Path(request["order_path"]), Path(request["model_path"])
        order, hashes = inspect_candidate_parent(parent, order_path, model_path, allow_joint_preview=True)
        nodes = order["recipe_snapshot"]["nodes"]
        is_condition_field = len(nodes) == 1 and nodes[0]["component"] == "FieldSurrogate"
        is_joint = len(nodes) == 1 and nodes[0]["component"] == "JointTemporalField"
        if is_joint:
            report["submission_status"] = "not_available"
        report["checked"].append("submission_prerequisites")
        report["observed_hashes"].update(hashes)
        body = IncrementalCandidateSubmit(**request["body"]).model_dump()
        recipe = candidate_recipe(order, parent["job_id"], hashes, body)
        if is_joint:
            from dsnnml.service.joint_candidate_validation import validate_joint_candidate

            return validate_joint_candidate(parent, order_path, recipe, body, report)
        if is_condition_field:
            from dsnnml.service.field_candidate_validation import validate_field_candidate

            return validate_field_candidate(parent, order_path, recipe, body, report)
        if {node["component"] for node in recipe["nodes"]} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}:
            from dsnnml.service.temporal_candidate_validation import validate_temporal_candidate

            return validate_temporal_candidate(parent, order_path, recipe, body, report)
        if any(node["component"] == "GNNTopologyModel" for node in recipe["nodes"]):
            from dsnnml.service.gnn_candidate_validation import validate_gnn_candidate

            return validate_gnn_candidate(parent, order_path, recipe, body, report)
        if any(node["component"] == "LSTMBlackbox" for node in recipe["nodes"]):
            from dsnnml.service.lstm_candidate_validation import validate_lstm_candidate

            return validate_lstm_candidate(parent, order_path, recipe, hashes, body, report, workspace)
        if recipe["nodes"][0]["component"] == "TransformerAnomalyDetector":
            from dsnnml.service.anomaly_candidate_validation import validate_anomaly_candidate

            return validate_anomaly_candidate(parent, order_path, recipe, body, report, workspace)
        graph = ModelGraph.from_dict(recipe)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        parameters = _parameters(SimpleNamespace(parameters=recipe["nodes"][0]["parameters"]))
        report["checked"].append("candidate_configuration")
        code, message = "CANDIDATE_DEVICE_CHECK_FAILED", "设备探测未正常完成，未判定设备资格通过。"
        device_runtime = ComputeDeviceRuntime()
        device = device_runtime.resolve(body["device"] or parent.get("device", "cpu"))
        device_runtime.ensure_execution_shape(device, profile.shape.value)
        report["resolved_device"] = device
        report["checked"].append("device_availability")
        code, message = "CANDIDATE_DATASET_INVALID", "新增数据须为可读取的本地 NPZ，合同、大小和摘要必须有效。"
        artifact = ArtifactRef.from_value(body["artifact"])
        if artifact.format.lower() not in ("", "npz", "application/x-npz"):
            raise ValueError("unsupported format")
        if artifact.metadata.get("contract_id", "grid-supervised-v1") != "grid-supervised-v1":
            raise ValueError("unsupported contract")
        path = artifact.local_path(verify_checksum=False)
        if path is None or not path.is_file() or path.suffix.lower() != ".npz":
            raise ValueError("local NPZ required")
        digest = _digest(path)
        if artifact.checksum and artifact.checksum.split(":")[-1].lower() != digest:
            raise ValueError("dataset checksum mismatch")
        report["observed_hashes"]["dataset_sha256"] = digest
        with open_cnn_dataset(path, parameters, workspace=workspace) as data:
            from dsnnml.domain.cnn_sample_provenance import (
                check_candidate_samples,
                validate_dataset_rows,
            )

            validate_dataset_rows(artifact, data)
            if body["assessment"] is not None:
                check_candidate_samples(body["assessment"], artifact)
            data.training_statistics()  # Training computes these even when inheriting parent statistics.
        if _digest(path) != digest:
            raise ValueError("dataset changed during validation")
        report["checked"].append("new_dataset_structure")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父快照无法安全加载，或权重、归一化、结构、新数据身份不符合继承规则。"
        payload = read_pinned_snapshot(order_path.parent, parameters["incremental"], "CNNFieldEncoder")
        import torch

        from dsnnml.models.cnn_designed import build_cnn_model

        # Shape-only model avoids allocating candidate weights or using a GPU.
        with torch.device("meta"):
            model = build_cnn_model(parameters)
        if "transfer" in parameters["incremental"]:
            from dsnnml.service.cnn_transfer import prepare_cnn_transfer, verify_cnn_transfer_parent

            code, message = "CNN_TRANSFER_INVALID", "CNN父状态或映射不满足完整模块继承规则，未生成有效继承清单。"
            verify_cnn_transfer_parent(order_path.parent, parameters["incremental"], payload)
            _, report["cnn_transfer_plan"], _ = prepare_cnn_transfer(payload, parameters, model, digest)
            report["checked"].append("cnn_transfer_mapping")
        else:
            validate_parent_snapshot(payload, parameters, model.state_dict(), digest)
        from dsnnml.training.cnn_update import cnn_update_plan

        report["cnn_update_plan"] = cnn_update_plan(model, parameters)
        if report["cnn_update_plan"] is not None:
            report["checked"].append("cnn_update_selection")
        report["checked"].extend(["snapshot_tensor_state", "normalization", "new_dataset_identity"])
        if "ewc" in parameters["incremental"]:
            import math

            from dsnnml.domain.cnn_ewc import MAX_ELEMENTS
            from dsnnml.service.candidate_assessment import open_assessment_dataset

            code, message = "CANDIDATE_EWC_DATA_INVALID", "EWC须CPU且旧训练数据摘要、实际train行数及预算须与父快照一致。"
            spec = parameters["incremental"]["ewc"]
            if device != "cpu" or spec["old_training_data"]["checksum"][7:].lower() != payload["dataset_sha256"]:
                raise ValueError("EWC device or parent dataset mismatch")
            with open_assessment_dataset(spec["old_training_data"], parameters, workspace=workspace) as (_, old):
                if (spec["sample_count"] > len(old.train_grids)
                        or spec["sample_count"] * (math.prod(old.train_grids.shape[1:]) + len(parameters["output_variables"])) > MAX_ELEMENTS):
                    raise ValueError("EWC sample budget mismatch")
            report["checked"].append("ewc_parent_train_data")
        if body["assessment"] is not None:
            from dsnnml.service.candidate_assessment import open_assessment_dataset

            # _parameters already validates assessment metadata and physical axes.
            for role, name_zh in (("retention_data", "旧场景评估"), ("adaptation_data", "新场景评估")):
                code = "CANDIDATE_" + role.upper() + "_INVALID"
                message = name_zh + "数据文件、摘要或网格结构不符合配对评估合同。"
                with open_assessment_dataset(body["assessment"][role], parameters, workspace=workspace) as (ref, data):
                    details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                               "test_samples": len(data.test_grids)}
                # Record only after the reader's exit hash has also passed.
                report["assessment_files"][role] = details
                report["checked"].append(role + "_files")
            report["assessment_status"] = "files_validated"
        report["eligible"] = True
        return report
    except CandidateParentError as exc:
        return _issue(report, exc.code, exc.message_zh)
    except ComputeDeviceError as exc:
        descriptions = {
            "INVALID_COMPUTE_DEVICE": "设备格式不合法，请使用 cpu、gpu、cuda 或 cuda:N。",
            "COMPUTE_DEVICE_UNAVAILABLE": "所选 CUDA 设备当前不可用，请检查环境和设备索引；不会自动降级为 CPU。",
            "COMPUTE_DEVICE_UNSUPPORTED": "所选执行路径不支持该设备。",
        }
        return _issue(report, exc.code, descriptions.get(exc.code, "设备资格检查未通过。"))
    except CnnDatasetError as exc:
        if code in ("CANDIDATE_RETENTION_DATA_INVALID", "CANDIDATE_ADAPTATION_DATA_INVALID"):
            return _issue(report, code, message)
        return _issue(report, exc.code, "新增数据不满足 CNN 网格、切分或有限数值合同，请使用数据集校验接口定位。")
    except Exception:
        # Do not return pickle/OS errors, file contents or service paths.
        return _issue(report, code, message)


if __name__ == "__main__":
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        sys.exit(2)
    target = Path(sys.argv[1])
    target.write_text(json.dumps(_validate(json.loads(raw), target.parent), ensure_ascii=False), encoding="utf-8")
