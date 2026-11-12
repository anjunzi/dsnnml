"""Same-grid branch of the shared time-limited, read-only candidate preview."""

import uuid


def validate_temporal_candidate(parent, order_path, recipe, body, report):
    import numpy as np

    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.candidate_validation import _issue
    from dsnnml.service.compute_device import (
        ComputeDeviceError,
        ComputeDeviceRuntime,
        ensure_candidate_device,
    )
    from dsnnml.service.temporal_candidate_assessment import MAX_BATCH_ELEMENTS
    from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
    from dsnnml.service.temporal_candidate_runtime import open_prepared_temporal_candidate

    code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选须为固定同网格 POD/LSTM/解码器配方，且训练预算符合限制。"
    try:
        graph = ModelGraph.from_dict(recipe)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        parameters = graph.metadata["temporal_data"]
        report["checked"].append("candidate_configuration")
        code, message = "CANDIDATE_DEVICE_CHECK_FAILED", "设备探测未正常完成，未判定通过。"
        ensure_candidate_device(recipe, body["device"] or parent.get("device", "cpu"))
        devices = ComputeDeviceRuntime()
        device = devices.resolve(body["device"] or parent.get("device", "cpu"))
        devices.ensure_execution_shape(device, profile.shape.value)
        report["resolved_device"] = device
        report["checked"].append("device_availability")
        code, message = "CANDIDATE_DATASET_INVALID", "新增同网格 NPZ 必须固定版本、摘要、有序测点/场变量，并满足时间窗和读取预算。"
        with open_temporal_candidate_data(body["artifact"], parameters) as (ref, _, identity):
            report["observed_hashes"].update(dataset_sha256=ref.checksum[7:].lower(),
                                             temporal_dataset_sha256=identity["sha256"], training_fields_sha256=identity["training_sha256"])
        report["checked"].append("new_dataset_structure")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父配方、POD、系数归一化、轴/采样间隔、实际新增训练内容或批量预算不符合继承规则。"
        preview = order_path.parent.parent / ("preview-" + uuid.uuid4().hex)
        with open_prepared_temporal_candidate(preview, recipe, body["artifact"]) as prepared:
            time_step = prepared.parent.time_step
        report["checked"].extend(["snapshot_tensor_state", "frozen_parent_recipe", "frozen_parent_pod",
                                   "coefficient_normalization", "temporal_window_and_sampling_interval",
                                   "new_dataset_identity", "batch_activation_estimate"])
        if body["assessment"] is not None:
            if parameters["sequence_length"] * len(parameters["point_ids"]) * len(parameters["field_variables"]) > MAX_BATCH_ELEMENTS:
                raise ValueError("assessment history width exceeds budget")
            for role in ("retention_data", "adaptation_data"):
                code, message = "CANDIDATE_" + role.upper() + "_INVALID", "固定同网格评估数据的版本、摘要、轴、采样间隔或测试窗口不符合父合同。"
                with open_temporal_candidate_data(body["assessment"][role], parameters) as (ref, data, _):
                    if not np.isclose(float(data.times[1] - data.times[0]), time_step, rtol=1e-6, atol=0):
                        raise ValueError("assessment sampling interval differs from parent")
                    details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                               "test_samples": len(data.plans["test"]), "sample_unit": "next_field_target"}
                report["assessment_files"][role] = details
                report["checked"].append(role + "_files")
            report["assessment_status"] = "files_validated"
        report["eligible"] = True
        return report
    except ComputeDeviceError as exc:
        return _issue(report, exc.code, "设备格式、可用性或执行路径资格未通过；不会自动降级为 CPU。")
    except Exception:
        return _issue(report, code, message)
