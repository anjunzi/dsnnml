"""LSTM branch of the existing timed, read-only candidate preflight."""


def validate_lstm_candidate(parent, order_path, recipe, hashes, body, report, workspace):
    import torch

    from dsnnml.domain.artifacts import ArtifactBindingSet
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.lstm_incremental import lstm_candidate_node
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.blackbox_execution import (
        blackbox_constraints,
        blackbox_preprocessing,
        build_graph_native_blackbox_config,
    )
    from dsnnml.service.candidate_validation import _issue
    from dsnnml.service.compute_device import (
        ComputeDeviceError,
        ComputeDeviceRuntime,
        ensure_candidate_device,
    )
    from dsnnml.service.lstm_candidate_data import open_lstm_candidate_data
    from dsnnml.service.lstm_incremental import validate_lstm_parent
    from dsnnml.service.lstm_snapshot import model_configuration
    from dsnnml.service.parent_snapshot import read_pinned_snapshot
    from dsnnml.training.builder import build_model, build_parquet_config

    code, message = "CANDIDATE_CONFIGURATION_INVALID", "候选配方不满足独立 LSTM 的固定结构和参数规则。"
    try:
        graph = ModelGraph.from_dict(recipe)
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        node = lstm_candidate_node(graph)
        bindings = ArtifactBindingSet.from_raw(graph, {node.node_id + ".training_data": body["artifact"]})
        cfg = build_graph_native_blackbox_config(profile, bindings, job_id="preview", job_dir=workspace)
        report["checked"].append("candidate_configuration")
        code, message = "CANDIDATE_DEVICE_CHECK_FAILED", "设备探测未正常完成，未判定设备资格通过。"
        devices = ComputeDeviceRuntime()
        ensure_candidate_device(recipe, body["device"] or parent.get("device", "cpu"))
        device = devices.resolve(body["device"] or parent.get("device", "cpu"))
        devices.ensure_execution_shape(device, profile.shape.value)
        report["resolved_device"] = device
        report["checked"].append("device_availability")
        data_config = build_parquet_config(cfg)
        constraints = blackbox_constraints(cfg, data_config.input_variables, data_config.output_variables)
        preprocessing = blackbox_preprocessing(cfg, data_config, constraints)
        code, message = "CANDIDATE_DATASET_INVALID", "新增数据须为摘要固定、版本和变量顺序明确的本地时序 Parquet，且窗口规模符合预算。"
        with open_lstm_candidate_data(body["artifact"], data_config) as (ref, _loaders, fingerprint):
            report["observed_hashes"]["dataset_sha256"] = ref.checksum[7:].lower()
            report["observed_hashes"]["window_dataset_sha256"] = fingerprint["sha256"]
        del _loaders
        report["checked"].append("new_dataset_structure")
        code, message = "CANDIDATE_SNAPSHOT_INVALID", "父 LSTM 快照无法安全加载，或结构、变量、预处理、权重、新数据身份不符合继承规则。"
        payload = read_pinned_snapshot(order_path.parent, {**node.parameters["incremental"], **hashes}, "LSTMBlackbox")
        with torch.device("meta"):
            model = build_model(cfg)
        validate_lstm_parent(payload, model_configuration(model), preprocessing, model.state_dict(), fingerprint)
        report["checked"].extend(["snapshot_tensor_state", "normalization", "new_dataset_identity"])
        if body["assessment"] is not None:
            for role in ("retention_data", "adaptation_data"):
                code, message = "CANDIDATE_" + role.upper() + "_INVALID", "固定评估时序文件、版本、摘要、变量或窗口规模不符合合同。"
                with open_lstm_candidate_data(body["assessment"][role], data_config) as (ref, loaders, _fingerprint):
                    windows = len(loaders[2].dataset)
                    details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                               "test_samples": windows * data_config.seq_len, "sample_unit": "window_step", "test_windows": windows}
                report["assessment_files"][role] = details
                report["checked"].append(role + "_files")
            report["assessment_status"] = "files_validated"
        report["eligible"] = True
        return report
    except ComputeDeviceError as exc:
        return _issue(report, exc.code, "设备格式、可用性或执行路径资格未通过；不会自动降级为 CPU。")
    except Exception:
        return _issue(report, code, message)
