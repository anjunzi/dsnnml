"""Fixed-field branch of the shared timed read-only candidate preflight."""

import uuid


def validate_gnn_candidate(parent, order_path, recipe, body, report):
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.candidate_validation import _issue
    from dsnnml.service.compute_device import ComputeDeviceError, ComputeDeviceRuntime
    from dsnnml.service.gnn_candidate_data import open_gnn_candidate_data
    from dsnnml.service.gnn_candidate_runtime import (
        open_prepared_gnn_candidate,
        resolved_candidate_parameters,
    )

    code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选须为无 PINN、非 HPO 的固定 POD/GNN 组合，且训练预算符合限制。"
    try:
        graph = ModelGraph.from_dict(recipe)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        parameters = resolved_candidate_parameters(graph)
        report["checked"].append("candidate_configuration")
        code, message = "CANDIDATE_DEVICE_CHECK_FAILED", "设备探测未正常完成，未判定通过。"
        devices = ComputeDeviceRuntime()
        device = devices.resolve(body["device"] or parent.get("device", "cpu"))
        devices.ensure_execution_shape(device, profile.shape.value)
        report["resolved_device"] = device
        report["checked"].append("device_availability")
        code, message = "CANDIDATE_DATASET_INVALID", "新增 NPZ 必须固定摘要、版本、工况及场变量顺序和环形拓扑，并满足数组及读取预算。"
        with open_gnn_candidate_data(body["artifact"], parameters) as (ref, _, identity):
            report["observed_hashes"].update(dataset_sha256=ref.checksum[7:].lower(),
                                             field_dataset_sha256=identity["sha256"], training_fields_sha256=identity["training_sha256"])
        report["checked"].append("new_dataset_structure")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父 GNN 配方、权重、冻结 POD 或实际新增训练数据身份不符合继承规则。"
        # Only a logical sibling name: no Run directory or order is created.
        preview = order_path.parent.parent / ("preview-" + uuid.uuid4().hex)
        with open_prepared_gnn_candidate(preview, recipe, body["artifact"]):
            pass
        report["checked"].extend(["snapshot_tensor_state", "frozen_parent_recipe", "frozen_parent_pod", "new_dataset_identity"])
        if body["assessment"] is not None:
            for role in ("retention_data", "adaptation_data"):
                code, message = "CANDIDATE_" + role.upper() + "_INVALID", "固定评估 NPZ 的摘要、版本、拓扑、变量和完整场 holdout 不符合合同。"
                with open_gnn_candidate_data(body["assessment"][role], parameters) as (ref, data, _):
                    details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                               "test_samples": len(data.holdout), "sample_unit": "field_sample"}
                report["assessment_files"][role] = details
                report["checked"].append(role + "_files")
            report["assessment_status"] = "files_validated"
        report["eligible"] = True
        return report
    except ComputeDeviceError as exc:
        return _issue(report, exc.code, "设备格式、可用性或执行路径资格未通过；不会自动降级为 CPU。")
    except Exception:
        return _issue(report, code, message)
