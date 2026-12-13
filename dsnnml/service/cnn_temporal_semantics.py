"""Read existing feature semantics only; never invoke the stage producer."""

import hashlib
import json
from pathlib import Path

CHECKS = ["registered_files", "dataset_binding", "source_identity", "feature_structure", "feature_descriptor",
          "model_and_optimizer_payload", "selected_model_binding"]
PENDING = ["feature_values_recomputed", "onnx_prediction_parity", "actual_recovery",
           "cross_version_recovery", "encoder_data_independence", "root_card_and_events",
           "resume_source_run_files", "reverse_references", "unknown_files", "release_approval"]


def result(job_id, status="not_checked", code=None):
    messages = {
        "RUN_NOT_SUCCEEDED": "仅检查成功Run，失败、取消或运行中不作语义通过判断。",
        "UNSUPPORTED_RECIPE": "仅支持已成功的固定冻结CNN→LSTM组合。",
        "SEMANTICS_BUSY": "已有语义检查，请稍后重试。",
        "SEMANTICS_TIMEOUT": "语义检查子进程超时并已终止，本次未完成。",
        "SEMANTICS_FAILED": "语义检查进程或报告异常，本次未完成。",
        "SEMANTICS_INVALID": "文件、数据、来源、特征、模型或优化器语义不一致，或无法安全读取。",
        "SEMANTICS_CHANGED": "检查期间权威记录或受检文件发生变化，不能判定通过。",
        "FILES_NOT_VERIFIED": "前置文件检查未通过，未进行特征语义检查。",
    }
    return {"schema_version": "1.1", "job_id": job_id, "status": status,
            "check_scope": "feature_source_model_and_optimizer", "checks": [], "model_identity": None,
            "feature_shape": None, "source_identity": None, "dataset_identity": None, "stage_identity": None,
            "issues": [] if code is None else [{"code": code, "description_zh": messages[code]}],
            "feature_values_recomputed": False, "training_performed": False,
            "cleanup_allowed": False, "references_checked": False, "pending_checks": list(PENDING),
            "description_zh": "核验特征、来源、完整模型/优化器载荷及最佳权重交付绑定；不重算特征或ONNX预测，不实际恢复、不授权删除。"}


def inspect_existing(request):
    """Called only in a bounded child with service-owned authority and file pins."""
    from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
    from dsnnml.service.candidate_parent import _read_file
    from dsnnml.service.cnn_temporal_observation import producer_implementation
    from dsnnml.service.cnn_temporal_source import _hash, load_cnn_temporal_source
    from dsnnml.service.cnn_temporal_stage import (
        CONTRACT,
        MAX_FEATURE_BYTES,
        MAX_FILE_BYTES,
        TemporalFeatureStage,
        _read_stage,
    )
    from dsnnml.service.cnn_temporal_validation import load_cnn_temporal_data

    job_id = request["job_id"]
    try:
        root = Path(request["root"]).absolute()
        if root.name != job_id or root != root.resolve(strict=True):
            raise ValueError("redirected workspace")
        order = request["order"]
        graph = normalize_cnn_temporal_recipe(order["recipe_snapshot"])
        source = graph["nodes"][0]["parameters"]
        parent = root.parent / source["source_job_id"]
        if parent == root or parent != parent.resolve(strict=True):
            raise ValueError("invalid source workspace")
        key = graph["nodes"][0]["node_id"] + ".training_data"
        if set(order["data_bindings"]) != {key}:
            raise ValueError("unexpected data bindings")
        ref, data = load_cnn_temporal_data(order["data_bindings"][key], graph["metadata"]["cnn_temporal_data"])
        encoder, evidence = load_cnn_temporal_source(parent, data.parameters, data.file_sha256,
                                                   expected_source_identity=source["expected_source_identity"])
        count, width = len(data.times), encoder.feature_dim
        if count * width * 4 > MAX_FEATURE_BYTES:
            raise ValueError("feature allocation limit")
        mean, scale = data.target_statistics()
        # Mirror the existing descriptor contract without editing identity-bound
        # producer code or calling its create/reuse path. No encoder forward.
        descriptor = {"contract": CONTRACT, "source_identity": evidence["source_identity"],
            "source_job_id": parent.name, "dataset_identity": data.identity,
            "dataset_version": ref.version, "artifact_id": ref.artifact_id,
            "binding_identity": _hash({"contract": "cnn-temporal-binding-v1", "source_identity": evidence["source_identity"],
                                       "dataset_identity": data.identity}),
            "parameters": data.parameters, "features_shape": [count, width],
            "target_mean": mean.tolist(), "target_scale": scale.tolist(),
            "window_counts": {name: len(rows) for name, rows in data.target_indices.items()},
            "extraction_batch_size": graph["metadata"]["cnn_temporal_execution"]["extraction_batch_size"],
        }
        pinned = next(item for item in request["files"] if item["relative_path"] == "cnn_temporal_features.npz")
        path = root / "cnn_temporal_features.npz"
        raw = _read_file(path, MAX_FILE_BYTES, missing_code="PARENT_ARTIFACT_MISSING")
        if len(raw) != pinned["size_bytes"] or hashlib.sha256(raw).hexdigest() != pinned["sha256"]:
            raise ValueError("feature changed after file observation")
        descriptor["implementation"] = producer_implementation(raw)
        descriptor["stage_identity"] = _hash(descriptor)
        features = _read_stage(raw, descriptor)  # Headers bounded before allocation, no pickle.
        # Bind the independently rebuilt descriptor to the successful stage too.
        stage_matched = False
        for item in request["files"]:
            name = item["relative_path"]
            if not name.startswith("stages/") or not name.endswith(".json"):
                continue
            stage_raw = _read_file(root / name, 2 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING")
            if len(stage_raw) != item["size_bytes"] or hashlib.sha256(stage_raw).hexdigest() != item["sha256"]:
                raise ValueError("stage changed")
            stage = json.loads(stage_raw)
            if stage["node_id"] == graph["nodes"][0]["node_id"]:
                if stage["output_artifacts"]["features"]["metadata"]["stage_identity"] != descriptor["stage_identity"]:
                    raise ValueError("feature descriptor differs from stage identity")
                stage_matched = True
        if not stage_matched:
            raise ValueError("missing source feature stage")
        from dsnnml.service.cnn_temporal_payload_semantics import inspect_payloads

        stage = TemporalFeatureStage(features, data, encoder, descriptor, path, pinned["sha256"], True)
        model_identity = inspect_payloads(root, order, graph, stage, request["files"],
                                          device=request.get("device", "cpu"))
        # Reobserve external bytes before reporting. This is not an atomic lease.
        data_raw = _read_file(ref.local_path(verify_checksum=False), 64 * 1024 * 1024,
                              missing_code="PARENT_ARTIFACT_MISSING")
        if hashlib.sha256(data_raw).hexdigest() != data.file_sha256:
            raise ValueError("dataset changed")
        if _read_file(path, MAX_FILE_BYTES, missing_code="PARENT_ARTIFACT_MISSING") != raw:
            raise ValueError("feature changed")
        report = result(job_id, "semantics_verified")
        report.update(checks=list(CHECKS), feature_shape=[count, width], model_identity=model_identity, source_identity=evidence["source_identity"],
                      dataset_identity=data.identity, stage_identity=descriptor["stage_identity"])
        return report
    except Exception:
        # Never disclose paths, numerical payloads, model state or pickle errors.
        return result(job_id, "invalid", "SEMANTICS_INVALID")
