"""Transformer branch of the shared timed, read-only candidate preflight."""

from types import SimpleNamespace


def validate_anomaly_candidate(parent, order_path, recipe, body, report, workspace):
    import torch

    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector
    from dsnnml.service.anomaly_candidate_data import open_anomaly_candidate_data
    from dsnnml.service.anomaly_execution import _parameters, build_anomaly_model_config
    from dsnnml.service.anomaly_incremental import validate_anomaly_parent
    from dsnnml.service.candidate_validation import _issue
    from dsnnml.service.compute_device import (
        ComputeDeviceError,
        ComputeDeviceRuntime,
        ensure_candidate_device,
    )
    from dsnnml.service.parent_snapshot import read_pinned_snapshot

    code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选配方不满足独立 Transformer 固定结构和参数规则。"
    try:
        graph = ModelGraph.from_dict(recipe)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        parameters = _parameters(SimpleNamespace(parameters=graph.nodes[0].parameters))
        report["checked"].append("candidate_configuration")
        code, message = "CANDIDATE_DEVICE_CHECK_FAILED", "设备探测未正常完成，未判定通过。"
        devices = ComputeDeviceRuntime()
        ensure_candidate_device(recipe, body["device"] or parent.get("device", "cpu"))
        device = devices.resolve(body["device"] or parent.get("device", "cpu"))
        devices.ensure_execution_shape(device, profile.shape.value)
        report["resolved_device"] = device
        report["checked"].append("device_availability")
        code, message = "CANDIDATE_DATASET_INVALID", "新增数据须为摘要、版本及传感器顺序固定的正常训练/校准/独立测试 NPZ，且规模符合预算。"
        with open_anomaly_candidate_data(body["artifact"], parameters, workspace=workspace) as (ref, _data, fingerprint):
            report["observed_hashes"].update(dataset_sha256=ref.checksum[7:].lower(),
                                             window_dataset_sha256=fingerprint["sha256"],
                                             training_windows_sha256=fingerprint["training_sha256"])
        report["checked"].append("new_dataset_structure")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父 Transformer 快照结构、传感器、权重、归一化、校准策略或新增训练窗口身份不兼容。"
        payload = read_pinned_snapshot(order_path.parent, parameters["incremental"], "TransformerAnomalyDetector")
        with torch.device("meta"):
            model = TransformerAnomalyDetector(build_anomaly_model_config(parameters))
        validate_anomaly_parent(payload, vars(model.config), parameters["sensor_variables"], model.state_dict(),
                                 fingerprint, parameters["threshold_quantile"])
        report["checked"].extend(["snapshot_tensor_state", "normalization", "new_dataset_identity", "calibration_policy"])
        if body["assessment"] is not None:
            for role in ("retention_data", "adaptation_data"):
                code, message = "CANDIDATE_" + role.upper() + "_INVALID", "固定评估 NPZ 的版本、摘要、传感器、标签或窗口规模不符合合同。"
                with open_anomaly_candidate_data(body["assessment"][role], parameters, workspace=workspace) as (ref, data, _identity):
                    count = len(data.test_windows)
                    details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                               "test_samples": count, "test_windows": count, "sample_unit": "window"}
                report["assessment_files"][role] = details
                report["checked"].append(role + "_files")
            report["assessment_status"] = "files_validated"
        report["eligible"] = True
        return report
    except ComputeDeviceError as exc:
        return _issue(report, exc.code, "设备格式、可用性或执行路径资格未通过；不会自动降级为 CPU。")
    except Exception:
        return _issue(report, code, message)
