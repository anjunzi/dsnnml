"""Bounded one-step CNN history contract; not a production graph admission."""

import copy
import math

from dsnnml.domain.cnn_geometry import spatial_constraints, spatial_shape

CONTRACT = "cnn-grid-sequence-v1"
MAX_BYTES = 64 * 1024 * 1024
MAX_FRAMES = 100000


def temporal_parameters_schema():
    def field(description, **spec):
        return dict(spec, description=description, description_zh=description)
    names = dict(type="array", minItems=1, uniqueItems=True, items={"type": "string", "minLength": 1})
    return {"type": "object", "additionalProperties": False,
        "required": ["input_variables", "target_variables", "sequence_length", "sample_period_seconds"],
        "allOf": spatial_constraints(),
        "properties": {
            "input_variables": field("网格C维的有序物理变量名，必须与来源CNN一致。", **names),
            "target_variables": field("目标K维的有序变量名，不是CNN旧回归目标或特征维名。", **names),
            "grid_height": field("网格高度H。", type="integer", minimum=2),
            "grid_width": field("网格宽度W。", type="integer", minimum=2),
            "spatial_dimension": field("逐帧卷积维度，必须与来源CNN一致；省略为2。时间窗口轴独立于卷积空间轴。", type="integer", enum=[1, 2, 3], default=2),
            "grid_length": field("一维逐帧网格长度；不是LSTM历史窗口长度。", type="integer", minimum=2),
            "grid_depth": field("三维逐帧网格深度D。", type="integer", minimum=2),
            "sequence_length": field("预测目标时刻之前的连续历史帧数L。", type="integer", minimum=1, maximum=1024),
            "stride": field("同一轨迹/切分段内窗口起点的步长。", type="integer", minimum=1, maximum=1024, default=1),
            "sample_period_seconds": field("固定相邻采样间隔，单位秒；预测跨度为一个采样间隔。", type="number", exclusiveMinimum=0),
        }}


def temporal_parameters(raw):
    schema = temporal_parameters_schema()
    if not isinstance(raw, dict) or set(schema["required"]) - set(raw) or set(raw) - set(schema["properties"]):
        raise ValueError("CNN temporal parameters require exactly the documented physical axes and window settings")
    result = copy.deepcopy(raw)
    result.setdefault("stride", 1)
    for name in ("input_variables", "target_variables"):
        values = result[name]
        if (not isinstance(values, list) or not values or any(not isinstance(v, str) or not v or v != v.strip() for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(name + " must contain unique nonempty trimmed variable names")
    spatial_shape(result)
    for name in ("sequence_length", "stride"):
        value = result[name]
        if type(value) is not int or value < (2 if name.startswith("grid_") else 1):
            raise ValueError(name + " must be a positive non-boolean integer within its bounds")
        if name in ("sequence_length", "stride") and value > 1024:
            raise ValueError(name + " must be <=1024")
    dt = result["sample_period_seconds"]
    try:
        valid_dt = type(dt) in (int, float) and math.isfinite(dt) and dt > 0
    except OverflowError:
        valid_dt = False
    if not valid_dt:
        raise ValueError("sample_period_seconds must be finite and positive")
    result["sample_period_seconds"] = float(dt)
    return result


def cnn_temporal_capability():
    from dsnnml.domain.cnn_temporal_graph import graph_contract
    from dsnnml.domain.cnn_temporal_retention import cnn_temporal_retention_policy

    return {"contract_id": CONTRACT, "status": "production_cpu_cuda", "format": "npz",
        "production_endpoint": "POST /production-orders", "supported_devices": ["cpu", "cuda:N"],
        "required_delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False},
        "graph_contract": graph_contract(),
        "retention_policy": cnn_temporal_retention_policy(),
        "parameters_schema": temporal_parameters_schema(), "max_file_bytes": MAX_BYTES,
        "max_uncompressed_bytes": MAX_BYTES, "max_frames": MAX_FRAMES,
        "arrays": {
            "grids": {"shape": ["T", "C", "H", "W"], "shapes_by_spatial_dimension": {"1": ["T", "C", "L"], "2": ["T", "C", "H", "W"], "3": ["T", "C", "D", "H", "W"]}, "dtype": "float32|float64", "description_zh": "逐帧物理网格；按spatial_dimension选择形状，默认二维。所有切分共用同一变量/网格语义。"},
            "targets": {"shape": ["T", "K"], "dtype": "float32|float64", "description_zh": "当前行时刻的物理目标；窗口仅用此前L帧预测此行。"},
            "times": {"shape": ["T"], "dtype": "float32|float64", "description_zh": "秒；每条轨迹严格递增并等间隔，不允许跨缺口拼窗。"},
            "trajectory_ids": {"shape": ["T"], "dtype": "int64", "description_zh": "非负轨迹编号，每个编号只出现于一个连续块；不同轨迹时间可重置。"},
            "split": {"shape": ["T"], "dtype": "uint8", "description_zh": "0训练、1验证、2测试；单条轨迹不得从后切分回到前切分。"},
        }, "validation_endpoint": "POST /component-features/cnn/temporal-data/validate",
        "source_validation_endpoint": "POST /jobs/{job_id}/cnn-temporal-source/validate",
        "source_validation_scope": "succeeded_standalone_non_hpo_cnn",
        "source_validation_timeout_seconds": 45,
        "production_training_supported": True, "source_weights_verified": False,
        "description_zh": "固定冻结CNN→LSTM单步预测。CPU提取特征，CPU或单卡CUDA训练LSTM，CPU导出/核验ONNX。默认同设备完整轮恢复；正整数checkpoint_interval_batches仅CPU。能力不代表数据独立性或发布批准；来源和数据执行时重验。"}
