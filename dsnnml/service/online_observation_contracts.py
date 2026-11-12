"""Online observation discovery uses the same limits as its local reader."""

import copy

from dsnnml.training.online.assessment import MAX_ELEMENTS

MODEL_LIMIT = 128 * 1024 * 1024
DATA_LIMIT = 16 * 1024 * 1024
METADATA_LIMIT = 2 * 1024 * 1024
_SPECS = {
    "online-observation-window-v1": {
        "dimensions": {"predictions": 2, "times_seconds": 1, "error_scales": 1},
        "shapes": {"predictions": ["N", "K"], "times_seconds": ["N"], "error_scales": ["K"]},
        "description_zh": "外供预测、非负严格递增的秒偏移及每输出固定正物理尺度，不推理或训练。"},
    "online-label-window-v1": {
        "dimensions": {"targets": 2, "times_seconds": 1},
        "shapes": {"targets": ["N", "K"], "times_seconds": ["N"]},
        "description_zh": "与观测同窗口/同序样本/物理输出/时刻的标签；缺失为证据不足。"},
}


def reader_spec(contract):
    return {"dimensions": copy.deepcopy(_SPECS[contract]["dimensions"]),
            "byte_limit": DATA_LIMIT, "element_limit": MAX_ELEMENTS, "axis_limit": 10000}


def observation_contract_catalog():
    from dsnnml.service.online_cnn_mapping import ATOL, RTOL
    from dsnnml.service.online_parent_history import MAX_DEPTH, MAX_SOURCE_BYTES
    from dsnnml.service.pod_projection_worker import MAX_JSON_BYTES, TIMEOUT_SECONDS

    return {"schema_version": "1.0", "scope": "supplied_observation_read_only_api",
        "top_level_flags_apply_to": "/online-observations/evaluate",
        "cnn_numeric_mapping": {"contract_id": "online-cnn-input-window-v1", "format": "uncompressed_npz",
            "arrays": {"grids": ["N", "C", "spatial_axes"]}, "spatial_dimensions": [1, 2, 3],
            "byte_limit": DATA_LIMIT, "combined_window_element_limit": MAX_ELEMENTS,
            "prediction_rtol": RTOL, "prediction_atol": ATOL, "parent_cpu_inference": True,
            "required_for_reviewed_submission": True,
            "description_zh": "CNN审查比较输入/标签映射行的float32值并复算固定父模型预测；不是历史预测来源、真实标签或物理单位认证。"},
        "production_order_supported": False, "general_dataset_validation_supported": False,
        "model_format_verification": False, "model_execution": False, "training": False,
        "parent_history": {"contract_id": "online-cnn-parent-history-v1", "max_depth": MAX_DEPTH,
            "max_source_bytes": MAX_SOURCE_BYTES,
            "scope": "service_orders_and_pinned_snapshots_with_declared_sample_ids",
            "description_zh": "受限追溯CNN父链及固定权重引用，累计大小为订单/快照/模型文件大小，非RSS或端到端耗时承诺；不重读祖先原始数据，不认证真实来源。"},
        "reviewed_candidate_submission": {"endpoint": "/online-observations/parents/{job_id}/candidates",
            "creates_candidate_run": True, "automatic": False, "device": "cpu",
            "description_zh": "显式确认来源未验证、固定幂等键与审查摘要后重新审查，复用候选训练入口；拒绝证据不足/变化。不发布；审计receipt不是授权令牌。"},
        "candidate_review": {"endpoint": "/online-observations/parents/{job_id}/candidate-review",
            "contract_id": "online-cnn-candidate-review-v1", "component": "CNNFieldEncoder", "device": "cpu",
            "creates_jobs": False, "execution_authorized": False,
            "optional_input_drift": {"schema": "ParentCNNDriftRequest",
                "contract_endpoint": "/online-drift/contracts", "insufficient_status": "insufficient_drift_evidence",
                "description_zh": "可选同窗口CNN网格漂移证据；样本不足阻止审查绑定提交，受理前重新核对来源；不是自动训练或发布许可。"},
            "description_zh": "重评观测、候选预检、受限父链与网格数值复算；可选漂移须同输入/样本/实际时间，不认证真实来源或物理单位，不提交训练。"},
        "parent_binding": {"endpoint": "/online-observations/parents/{job_id}/evaluate",
            "contract_id": "online-parent-bound-observation-assessment-v1",
            "scope": "service_run_and_current_candidate_parent_bytes",
            "description_zh": "复用既有候选父检查，前后复核成功Run/配方/快照/模型；不证明预测执行、物理轴、样本全新或候选准入。HPO及其它未支持父类型不因此开放。"},
        "contracts": [{"contract_id": name, **copy.deepcopy(spec),
                       "byte_limit": DATA_LIMIT, "element_limit": MAX_ELEMENTS}
                      for name, spec in _SPECS.items()],
        "model_contract_id": "online-model-reference-v1", "model_byte_limit": MODEL_LIMIT,
        "metadata_byte_limit_per_reference": METADATA_LIMIT, "transport_json_byte_limit": MAX_JSON_BYTES,
        "total_numeric_element_limit": MAX_ELEMENTS, "worker_timeout_seconds": TIMEOUT_SECONDS,
        "worker_slot_scope": "one_per_application_process_shared_with_pod",
        "format": "uncompressed_npz", "npy_versions": ["1.0", "2.0"],
        "dimension_limits": {"N": [1, 10000], "K": [1, 512]},
        "constraints_zh": ["仅读取外部授权且已物化的本地来源，明确版本和小写SHA256",
            "样本ID唯一、有序；标签时间/坐标/单位与预测完全相同，不重排或插值",
            "time_origin显式UTC，times_seconds为非负严格递增偏移",
            "声明一致不证明模型执行、标签真实、样本全新或尺度合理；不得自动训练/发布",
            "元数据须同时满足请求/报告总JSON额度；子进程超时不等于端到端HTTP耗时保证"]}
