"""Pure shared CNN/LSTM training parameter contract, without Torch imports."""

import copy
import math

from dsnnml.domain.lstm_architecture import lstm_definition_schema, validate_lstm_definition


def training_parameters_schema():
    def field(description, **spec):
        return dict(spec, description=description, description_zh=description)
    definition = lstm_definition_schema()
    widths = definition["properties"]["architecture"]["properties"]["hidden_dims"]
    widths["maxItems"] = 4
    widths["items"]["maximum"] = 512
    widths["description"] = widths["description_zh"] = "固定CNN组合适用1到4层，每层宽度1到512；不改变独立LSTM定义上限。"
    return {"type": "object", "additionalProperties": False,
        "allOf": [{"not": {"required": ["component_definition", name]}} for name in ("hidden_dims", "dropout")],
        "properties": {
        "component_definition": field("可选的完整已保存LSTM定义，含身份、版本与摘要；不含权重，不能与hidden_dims/dropout混用。固定组合仍限1..4层、每层≤512。", **definition),
        "epochs": field("总训练轮数，包含续训已完成轮数；恢复时不能追加或改变预算。", type="integer", minimum=1, maximum=256, default=20),
        "batch_size": field("每次优化使用的历史窗口数，不是CNN逐帧提取批量。", type="integer", minimum=1, maximum=256, default=16),
        "lr": field("LSTM Adam学习率；不更新冻结CNN。", type="number", minimum=1e-6, maximum=.1, default=.001),
        "seed": field("初始化和打乱窗口的随机种子；恢复同时校验实际随机状态。", type="integer", minimum=0, maximum=2**32 - 1, default=42),
        "hidden_dims": field("各LSTM层宽度；实际特征/目标维数绑定后另校验500万参数上限。", type="array", minItems=1, maxItems=4,
                             items={"type": "integer", "minimum": 1, "maximum": 512}, default=[16]),
        "dropout": field("每个LSTM层输出后的丢弃率，含最后一层；单层也生效，评估关闭。", type="number", minimum=0, maximum=.8, default=0.),
        "checkpoint_interval_batches": field("CPU每隔多少个完整LSTM优化批次保存恢复点；0仅完整轮，正值也保存轮尾批次。不是batch_size；失败重试不能修改，不更新冻结CNN。", type="integer", minimum=0, default=0),
    }}


def training_parameters(raw):
    properties = training_parameters_schema()["properties"]
    defaults = {key: value["default"] for key, value in properties.items() if "default" in value}
    if not isinstance(raw, dict) or set(raw) - set(properties):
        raise ValueError("unknown CNN temporal training parameters")
    custom = "component_definition" in raw
    if custom:
        if set(raw) & {"hidden_dims", "dropout"}:
            raise ValueError("CNN temporal component_definition cannot combine hidden_dims/dropout")
        for name in ("hidden_dims", "dropout"):
            defaults.pop(name)
    result = copy.deepcopy({**defaults, **raw})
    if custom:
        result["component_definition"] = validate_lstm_definition(result["component_definition"])
    structure = result["component_definition"]["architecture"] if custom else result
    if type(result["checkpoint_interval_batches"]) is not int or result["checkpoint_interval_batches"] < 0:
        raise ValueError("invalid CNN temporal checkpoint_interval_batches")
    for key, low, high in (("epochs", 1, 256), ("batch_size", 1, 256), ("seed", 0, 2**32 - 1)):
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise ValueError("invalid CNN temporal " + key)
    for key, low, high in (("lr", 1e-6, .1), ("dropout", 0, .8)):
        target = structure if key == "dropout" else result
        value = target[key]
        if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
            raise ValueError("invalid CNN temporal " + key)
        target[key] = float(value)
    dims = structure["hidden_dims"]
    if not isinstance(dims, list) or not 1 <= len(dims) <= 4 or any(type(v) is not int or not 1 <= v <= 512 for v in dims):
        raise ValueError("invalid CNN temporal hidden_dims")
    return result


def training_structure(raw):
    """Resolve one structural authority without adding shadow fields to a definition."""
    parameters = training_parameters(raw)
    structure = parameters["component_definition"]["architecture"] if "component_definition" in parameters else parameters
    return {key: copy.deepcopy(structure[key]) for key in ("hidden_dims", "dropout")}


def resolved_training_parameters(raw, interval=0):
    """Resolve the internal explicit keyword and public node setting once."""
    result = training_parameters(raw)
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid CNN temporal checkpoint interval")
    configured = result["checkpoint_interval_batches"]
    if interval and configured and interval != configured:
        raise ValueError("conflicting CNN temporal checkpoint intervals")
    result["checkpoint_interval_batches"] = interval or configured
    return result
