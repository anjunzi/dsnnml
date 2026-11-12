"""Identification discovery and array reader share one numerical contract."""

import copy

TOTAL_ELEMENT_LIMIT = 1048576
TOTAL_ESTIMATED_WORK_LIMIT = 50000000
_SPECS = {
    "pod-identification-basis-v1": {
        "dimensions": {"basis": 2, "mean": 1}, "byte_limit": 8 * 1024 * 1024,
        "element_limit": TOTAL_ELEMENT_LIMIT, "axis_limit": 2048,
        "shapes": {"basis": ["n", "r"], "mean": ["n"]},
        "description_zh": "只用训练实验组拟合的固定欧氏正交基底及均值，提供fit_group_ids",
    },
    "pod-identification-trajectory-v1": {
        "dimensions": {"states": 2, "controls": 2, "outputs": 2, "times_seconds": 1},
        "byte_limit": 32 * 1024 * 1024, "element_limit": TOTAL_ELEMENT_LIMIT, "axis_limit": 10001,
        "shapes": {"states": ["T+1", "n"], "controls": ["T", "m"], "outputs": ["T", "p"], "times_seconds": ["T+1"]},
        "description_zh": "独立实验轨迹，固定秒采样，控制区间保持，输出为区间起点；role及group_id显式声明",
    },
}


def reader_spec(contract):
    return {key: copy.deepcopy(value) for key, value in _SPECS[contract].items()
            if key in {"dimensions", "byte_limit", "element_limit", "axis_limit"}}


def identification_contract_catalog():
    return {"schema_version": "1.0", "scope": "standalone_pod_identification_api_and_order",
        "production_order_supported": True, "general_dataset_validation_supported": True,
        "general_dataset_validation_scope": "single_file_only",
        "whole_order_admission_verified": False,
        "numerical_prerequisite_validation": {"supported": True, "method": "POST",
            "path": "/pod-identifications/validate", "scope": "training_design_only",
            "training_performed": False, "full_execution_verified": False,
            "worker_timeout_seconds": 30, "shared_slots_per_process": 1,
            "description_zh": "整单输入与基底/训练设计数值前提；无拟合/登记/Run，父进程重验来源，非端到端时限或生产许可"},
        "contracts": [{"contract_id": name, **copy.deepcopy(spec)} for name, spec in _SPECS.items()],
        "total_element_limit": TOTAL_ELEMENT_LIMIT,
        "total_estimated_work_limit": TOTAL_ESTIMATED_WORK_LIMIT,
        "format": "uncompressed_npz", "npy_versions": ["1.0", "2.0"],
        "dimension_limits": {"n": [1, 2048], "r": [1, 256], "m": [1, 128], "p": [1, 512], "T": [1, 10000]},
        "constraints_zh": ["所有输入必须固定version与sha256，仅已授权本地文件",
            "r不得大于n，基底正交；总元素与5000万估算运算预算同时生效",
            "训练/验收各1至128条，训练合计不超过10000转移；满秩且列缩放条件数不超过1e8",
            "训练/验收来源组互斥，基底拟合组仅来自训练；重复ID/字节/数值轨迹拒绝",
            "有序坐标与单位一致，不自动重采样、换单位或重排；声明真实性由提供方负责",
            "训练残差不是自由预测精度，登记成功不等于业务验收通过"]}
