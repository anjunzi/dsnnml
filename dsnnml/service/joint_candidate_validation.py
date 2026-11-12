"""Joint files/configuration preview inside the shared bounded child process.

No training, model execution, optimizer construction, Run creation or submission
authorization. Callers supply authoritative parent status; saved file status is
independently checked, not used as a substitute for that authority.
"""

import uuid


def validate_joint_candidate(parent, order_path, recipe, body, report):
    import numpy as np

    from dsnnml.domain.joint_incremental import _profile
    from dsnnml.service.candidate_validation import _issue
    from dsnnml.service.compute_device import ComputeDeviceRuntime
    from dsnnml.service.joint_parent import read_joint_parent
    from dsnnml.service.temporal_candidate_assessment import MAX_BATCH_ELEMENTS
    from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
    from dsnnml.training.joint_candidate_identity import validate_joint_candidate_data
    from dsnnml.training.joint_temporal import data_parameters

    report["submission_status"] = "not_available"
    report["pending_checks"].extend(["joint_candidate_order_admission", "joint_candidate_retry_admission"])
    code, message = "CANDIDATE_CONFIGURATION_INVALID", "Joint候选冻结成功直接父配方，仅可编辑epochs/batch_size/lr/seed，可选固定同网格配对评估；不支持跨结构迁移。"
    try:
        profile, _ = _profile(recipe, candidate=True)
        report["checked"].append("candidate_configuration")
        requested = body["device"] or parent.get("device", "cpu")
        if not isinstance(requested, str) or requested.strip().lower() != "cpu":
            return _issue(report, "COMPUTE_DEVICE_UNSUPPORTED", "Joint 候选预检仅支持 CPU；父为 CUDA 时须显式指定 cpu，不探测 GPU、不自动降级。")
        report["resolved_device"] = ComputeDeviceRuntime().resolve(requested)
        report["checked"].append("device_availability")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父 Joint 配方、阶段、原生权重或实际训练证据不满足冻结继承规则。"
        # This non-existent sibling is an ownership anchor, never a Run folder.
        preview = order_path.parent.parent / ("preview-" + uuid.uuid4().hex)
        prepared = read_joint_parent(preview, recipe)
        report["checked"].extend(["snapshot_tensor_state", "frozen_parent_recipe", "frozen_parent_pod",
                                   "coefficient_normalization", "physical_field_normalization"])
        code, message = "CANDIDATE_DATASET_INVALID", "Joint 新增数据须为版本与摘要固定的本地同网格 NPZ，轴、窗口、时间和读取预算须合法。"
        with open_temporal_candidate_data(body["artifact"], data_parameters(profile.graph.nodes[0].parameters)) as (ref, data, identity):
            report["observed_hashes"].update(dataset_sha256=ref.checksum[7:].lower(),
                temporal_dataset_sha256=identity["sha256"], training_fields_sha256=identity["training_sha256"])
            report["checked"].append("new_dataset_structure")
            code, message = "CANDIDATE_DATASET_INCOMPATIBLE", "Joint 新数据的轴/采样间隔、实际训练观测或批量规模不满足父模型合同；只修改文件名、版本或测试段不算新增训练观测。"
            actual = validate_joint_candidate_data(prepared.fit, prepared.evidence, data, prepared.budget["batch_size"])
            if actual != identity:
                raise ValueError("joint candidate data identity changed during preview")
            # Exit hash failures describe dataset integrity, not a numerical model.
            code, message = "CANDIDATE_DATASET_INVALID", "Joint 新数据在读取后已变化，不能判定预检通过。"
        report["checked"].extend(["temporal_window_and_sampling_interval", "new_dataset_identity", "batch_activation_estimate"])
        if body["assessment"] is not None:
            code, message = "CANDIDATE_ASSESSMENT_INVALID", "Joint 配对评估历史窗口超过受控元素预算。"
            parameters = data_parameters(profile.graph.nodes[0].parameters)
            if prepared.fit.model.sequence_length * prepared.fit.model.field_dim > MAX_BATCH_ELEMENTS:
                raise ValueError("assessment history width exceeds budget")
            for role in ("retention_data", "adaptation_data"):
                code, message = "CANDIDATE_" + role.upper() + "_INVALID", "固定同网格评估数据的版本、摘要、轴、采样间隔或测试窗口不符合父合同。"
                with open_temporal_candidate_data(body["assessment"][role], parameters) as (ref, data, _):
                    if not np.isclose(float(data.times[1] - data.times[0]), prepared.fit.time_step, rtol=1e-6, atol=0):
                        raise ValueError("assessment sampling interval differs from parent")
                    details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                        "test_samples": len(data.plans["test"]), "sample_unit": "next_field_target"}
                report["assessment_files"][role] = details
                report["checked"].append(role + "_files")
            report["assessment_status"] = "files_validated"
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父 Joint 状态、配方或固定制品在预检期间变化，不能判定通过。"
        if read_joint_parent(preview, recipe).identity != prepared.identity:
            raise ValueError("joint parent changed during preview")
        report["eligible"] = True
        return report
    except Exception:
        # Never expose raw paths, tensor contents or deserialization exceptions.
        return _issue(report, code, message)
