"""Machine-readable contracts for the standalone POD API, not graph training."""

import copy

_SPECS = {
    "pod-continuous-source-v1": {
        "description_zh": "已知连续源算子，不是离散状态转移矩阵",
        "binding": "POST /pod-projections: source",
        "dimensions": {"A": 2, "B": 2, "C": 2, "D": 2},
        "shapes": {"A": ["n", "n"], "B": ["n", "m"], "C": ["p", "n"], "D": ["p", "m"]},
        "byte_limit": 64 * 1024 * 1024, "element_limit": 7 * 1024 * 1024, "axis_limit": 2048,
        "metadata_fields": ["contract_id", "coordinate_frame", "states", "controls", "outputs"],
    },
    "pod-fixed-basis-v1": {
        "description_zh": "已有固定欧氏正交POD基底及均值，不拟合或重排坐标",
        "binding": "POST /pod-projections: basis",
        "dimensions": {"basis": 2, "mean": 1},
        "shapes": {"basis": ["n", "r"], "mean": ["n"]},
        "byte_limit": 8 * 1024 * 1024, "element_limit": 1024 * 1024, "axis_limit": 2048,
        "metadata_fields": ["contract_id", "coordinate_frame", "states"],
    },
    "pod-projection-trajectory-v1": {
        "description_zh": "固定相对秒时间网格、区间控制与参考轨迹；支持输入/包身份校验及独立自由预测误差评估",
        "binding": "POST /pod-projections/evaluate: trajectory",
        "dimensions": {"initial_state": 1, "controls": 2, "times_seconds": 1,
                       "reference_states": 2, "reference_outputs": 2},
        "shapes": {"initial_state": ["n"], "controls": ["T", "m"], "times_seconds": ["T+1"],
                   "reference_states": ["T+1", "n"], "reference_outputs": ["T", "p"]},
        "byte_limit": 32 * 1024 * 1024, "element_limit": 1024 * 1024, "axis_limit": 10001,
        "metadata_fields": ["contract_id", "projection_sha256", "coordinate_frame", "states", "controls", "outputs",
                            "time_unit", "control_hold", "output_alignment"],
    },
}


def npz_spec(contract_id):
    return copy.deepcopy(_SPECS[contract_id])


def projection_contract_catalog():
    return {"schema_version": "1.0", "scope": "standalone_pod_projection_api_and_order",
            "production_order_supported": True,
            "general_dataset_validation_supported": True,
            "general_dataset_validation_scope": "single_file_only",
            "whole_order_admission_verified": False,
            "projection_identity_validation": {
                "supported": True, "method": "POST", "path": "/pod-projections/validate",
                "scope": "actual_projection_package_identity", "training_performed": False,
                "rollout_performed": False, "registration_performed": False,
                "full_execution_verified": False, "worker_timeout_seconds": 30,
                "shared_worker_slots_per_process": 1,
                "description_zh": "实际构建并回读包，与固定轨迹声明摘要比对；不保存/登记包，不推进或评估误差，不授予整单资格。30秒仅为子进程限制。",
            },
            "contracts": [{"contract_id": name, **npz_spec(name)} for name in _SPECS],
            "format": "npz_uncompressed", "npy_versions": ["1.0", "2.0"],
            "numeric_types": "finite real integer/float, itemsize<=8; no object/complex/bool",
            "dimension_limits": {"n": [1, 2048], "r": [1, 256], "m": [1, 128], "p": [1, 512], "T": [1, 10000]},
            "constraints_zh": ["r不能大于n；维度预算与数组总元素预算同时生效",
                "ArtifactRef必须为dataset/npz且固定version与sha256；仅已授权绝对本地文件",
                "状态、控制、输出为有序name/unit列表；源与基底状态及coordinate_frame完全一致",
                "轨迹projection_sha256绑定整个投影ZIP，time_unit=s、control_hold=zero_order、output_alignment=interval_start",
                "时间从0开始匹配固定周期；T个控制、T+1个状态、T个起点输出；参考初态一致",
                "单位不自动换算，物理声明真实性由提供方负责；数值通过不等于业务达标"]}
