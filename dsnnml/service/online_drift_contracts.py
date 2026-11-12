"""Shared drift reader/discovery specification, not training admission."""

from dsnnml.service.online_observation_contracts import DATA_LIMIT, METADATA_LIMIT
from dsnnml.training.online.drift import MAX_ELEMENTS

WINDOW_CONTRACT = "online-input-drift-window-v1"
REPORT_CONTRACT = "online-pinned-input-drift-v1"


def reader_spec():
    return dict(dimensions={"inputs": 2, "times_seconds": 1}, byte_limit=DATA_LIMIT,
                element_limit=MAX_ELEMENTS, axis_limit=10000, preserve_dtype=True)


def drift_contract_catalog():
    from dsnnml.service.pod_projection_worker import MAX_JSON_BYTES, TIMEOUT_SECONDS

    return {
        "schema_version": "1.0", "endpoint": "/online-drift/evaluate",
        "parent_binding": {"endpoint": "/online-drift/parents/{job_id}/evaluate",
            "component": "CNNFieldEncoder", "reference_split": "train", "model_execution": False,
            "description_zh": "服务选择父参数/旧训练数据；逐特征显式channel/spatial_index网格值绑定，不认证单位或真实来源，不自动训练。"},
        "window_contract_id": WINDOW_CONTRACT, "report_contract_id": REPORT_CONTRACT,
        "format": "uncompressed_npz", "npy_versions": ["1.0", "2.0"],
        "arrays": {"inputs": ["N", "K"], "times_seconds": ["N"]},
        "reader": reader_spec(), "dimension_limits": {"N": [1, 10000], "K": [1, 512]},
        "total_numeric_element_limit": MAX_ELEMENTS, "metadata_byte_limit_per_reference": METADATA_LIMIT,
        "transport_json_byte_limit": MAX_JSON_BYTES, "worker_timeout_seconds": TIMEOUT_SECONDS,
        "worker_slot_scope": "one_per_application_process_shared_with_pod_and_observations",
        "required_metadata": ["contract_id", "window_id", "sample_ids", "sample_namespace", "features",
                              "coordinate_frame", "time_origin", "time_unit"],
        "policy": {
            "thresholds": {"type": "array[number]", "item_range": [0, 1], "required": True,
                "default": None, "description_zh": "每列一个阈值，严格大于才超限；须业务校准，不是p值。"},
            "minimum_samples": {"type": "integer", "range": [1, 10000], "required": True,
                "default": None, "description_zh": "两个窗口分别满足的最小样本数；不足不判正常。"}},
        "statuses": ["threshold_exceeded", "within_thresholds", "insufficient_samples"],
        "model_execution": False, "training": False, "creates_jobs": False,
        "model_binding_verified": False, "execution_authorized": False,
        "constraints_zh": [
            "两个本地ArtifactRef均须明确版本/小写SHA256，调用方负责访问授权；拒绝网络来源。",
            "features为同序name/unit，两窗坐标系/命名空间/显式UTC原点相同，不转换单位或重排。",
            "times_seconds非负严格递增，当前首偏移晚于参考末偏移；窗口ID不同，样本ID声明不交叉。",
            "每窗最多10000行/512列，合计inputs、times_seconds和阈值不超过100万元素。",
            "只读实数至多64位，整数绝对值不超过2^53；拒绝非有限、布尔、对象与复数。",
            "逐列经验CDF距离不判断联合分布、时间趋势、统计显著性或模型精度。",
            "文件摘要和声明一致不证明真实来源、采样独立性或物理语义；不能自动训练或发布。",
            "30秒是子进程限制，不是端到端HTTP或内存用量保证。"]}
