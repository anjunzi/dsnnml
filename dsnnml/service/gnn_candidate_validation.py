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
    from dsnnml.training.gnn_candidate import validate_candidate_batch_budget

    code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选须为非 HPO 固定 POD/GNN 组合，可选冻结 PINN 规则，训练预算须符合限制。"
    try:
        graph = ModelGraph.from_dict(recipe)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        parameters = resolved_candidate_parameters(graph)
        report["checked"].append("candidate_configuration")
        code, message = "CANDIDATE_DEVICE_CHECK_FAILED", "设备探测未正常完成，未判定通过。"
        devices = ComputeDeviceRuntime()
        from dsnnml.service.compute_device import ensure_candidate_device

        ensure_candidate_device(recipe, body["device"] or parent.get("device", "cpu"))
        device = devices.resolve(body["device"] or parent.get("device", "cpu"))
        devices.ensure_execution_shape(device, profile.shape.value)
        report["resolved_device"] = device
        report["checked"].append("device_availability")
        code, message = "CANDIDATE_DATASET_INVALID", "新增 NPZ 必须固定摘要、版本、工况及场变量顺序和环形拓扑，并满足数组及读取预算。"
        with open_gnn_candidate_data(body["artifact"], parameters) as (ref, data, identity):
            report["observed_hashes"].update(dataset_sha256=ref.checksum[7:].lower(),
                                             field_dataset_sha256=identity["sha256"], training_fields_sha256=identity["training_sha256"])
            counts = (len(data.train), len(data.validation), len(data.holdout))
        report["checked"].append("new_dataset_structure")
        code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选批量超过训练/验证/完整场评估的粗略激活预算，请减小 batch_size；通过也不保证显存容量。"
        validate_candidate_batch_budget(parameters["n_rings"] * parameters["n_sectors"], parameters["hidden_dim"],
                                         parameters["n_layers"], parameters["batch_size"], counts)
        report["checked"].append("batch_activation_estimate")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父 GNN 配方、权重、冻结 POD、物理规则证据或实际新增训练数据身份不符合继承规则。"
        # Only a logical sibling name: no Run directory or order is created.
        preview = order_path.parent.parent / ("preview-" + uuid.uuid4().hex)
        with open_prepared_gnn_candidate(preview, recipe, body["artifact"]):
            pass
        report["checked"].extend(["snapshot_tensor_state", "frozen_parent_recipe", "frozen_parent_pod", "new_dataset_identity"])
        if any(node.component == "PINNConstraint" for node in graph.nodes):
            report["checked"].append("frozen_parent_physics_contract")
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
