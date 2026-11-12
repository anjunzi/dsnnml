"""Versioned bounded native-state JSON codec; no pickle or session mutation.

Registered identities and control metadata are checked here. Exact ONNX state
names/shapes are checked by restore_paired_sessions before session publication.
"""

import base64
import copy
import math

import numpy as np
import torch

from dsnnml.inference.engine import EngineError, PairedStepResult, StepResult
from dsnnml.inference.transition import validate_transition_models
from dsnnml.models.transition_layer import SmoothTransitionConfig, SmoothTransitionLayer

STATE_BYTES = 8 * 1024 * 1024


def _fields(value, names):
    if not isinstance(value, dict) or set(value) != set(names.split()):
        raise EngineError("双轨快照字段不匹配")


def _array(value, dtype):
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(dtype) or not np.isfinite(value).all():
        raise EngineError("双轨快照数组类型或有限值不符")
    if not 1 <= value.ndim <= 8 or not 0 < value.nbytes <= STATE_BYTES:
        raise EngineError("双轨快照数组规模超限")
    return dict(shape=list(value.shape), dtype=dtype,
                data=base64.b64encode(value.astype(dtype, copy=False).tobytes()).decode("ascii"))


def _decode_array(value, dtype, budget):
    _fields(value, "shape dtype data")
    shape = value["shape"]
    if (value["dtype"] != dtype or not isinstance(shape, list) or not 1 <= len(shape) <= 8
            or any(type(dim) is not int or not 1 <= dim <= 2 * 1024 * 1024 for dim in shape)):
        raise EngineError("双轨快照数组形状或类型无效")
    count = math.prod(shape)
    size = count * np.dtype(dtype).itemsize
    if size > budget[0]:
        raise EngineError("双轨快照数组字节预算超限")
    text = value["data"]
    if not isinstance(text, str) or len(text) != 4 * ((size + 2) // 3):
        raise EngineError("双轨快照数组编码长度不符")
    try:
        raw = base64.b64decode(text, validate=True)
    except (ValueError, UnicodeError) as exc:
        raise EngineError("双轨快照数组编码无效") from exc
    if len(raw) != size or base64.b64encode(raw).decode("ascii") != text:
        raise EngineError("双轨快照数组字节不符")
    array = np.frombuffer(raw, dtype=dtype).reshape(shape)
    if not np.isfinite(array).all():
        raise EngineError("双轨快照包含非有限值")
    budget[0] -= size
    return array.copy()


def encode_transition_snapshot(engine, references, states, *, next_step, last_time, last_response):
    _fields(states, "high low")
    size = 0
    for item in states.values():
        _fields(item, "model_id model_sha256 states")
        if not isinstance(item["states"], dict) or not 1 <= len(item["states"]) <= 128:
            raise EngineError("双轨快照状态字段数量无效")
        for value in item["states"].values():
            if not isinstance(value, np.ndarray):
                raise EngineError("双轨快照状态须为数组")
            size += value.nbytes
            if size > STATE_BYTES:
                raise EngineError("双轨快照状态字节预算超限")
    encoded_states = {}
    for side in ("high", "low"):
        item = states[side]
        encoded_states[side] = dict(model_id=item["model_id"], model_sha256=item["model_sha256"],
            states={name: _array(value, "<f4") for name, value in item["states"].items()})
    response = None
    if last_response is not None:
        key, result = last_response
        response = dict(step=key[0], time=key[1],
            inputs=_array(np.frombuffer(key[2], dtype="<f4"), "<f4"),
            outputs=_array(result.outputs, "<f8"))
        for side in ("high", "low"):
            value = getattr(result, side)
            response[side] = dict(outputs=_array(value.outputs, "<f4"), latency_us=value.latency_us,
                model_id=value.model_id, model_sha256=value.model_sha256, binding_revision=value.binding_revision)
    record = dict(schema_version=1, references=copy.deepcopy(references), states=encoded_states,
                  next_step=next_step, last_time=last_time, last_response=response)
    decode_transition_snapshot(engine, record)
    return record


def decode_transition_snapshot(engine, record):
    _fields(record, "schema_version references states next_step last_time last_response")
    if type(record["schema_version"]) is not int or record["schema_version"] != 1:
        raise EngineError("双轨快照版本不支持")
    refs = record["references"]
    _fields(refs, "high low window initial_state_policy")
    if refs["initial_state_policy"] != "zero":
        raise EngineError("双轨快照初始策略无效")
    infos = validate_transition_models(engine, refs["high"], refs["low"], kind="stateful_step")
    _fields(refs["window"], "t_start t_end smoothness")
    layer = SmoothTransitionLayer(SmoothTransitionConfig(**refs["window"]))
    step, time = record["next_step"], record["last_time"]
    if type(step) is not int or not 0 <= step <= 2048:
        raise EngineError("双轨快照步号无效")
    if ((step == 0 and (time is not None or record["last_response"] is not None))
            or (step > 0 and (type(time) not in (int, float) or not math.isfinite(time)))):
        raise EngineError("双轨快照时间与步号不一致")
    _fields(record["states"], "high low")
    state_budget, states = [STATE_BYTES], {}
    for side in ("high", "low"):
        item = record["states"][side]
        _fields(item, "model_id model_sha256 states")
        if any(item[key] != refs[side][key] for key in ("model_id", "model_sha256")):
            raise EngineError("双轨快照两侧身份不一致")
        if (not isinstance(item["states"], dict) or not 1 <= len(item["states"]) <= 128
                or any(not isinstance(name, str) or not 1 <= len(name) <= 128 for name in item["states"])):
            raise EngineError("双轨快照状态名称无效")
        decoded = {name: _decode_array(value, "<f4", state_budget) for name, value in item["states"].items()}
        if step == 0 and any(np.any(value != 0) for value in decoded.values()):
            raise EngineError("零步双轨快照状态必须为零")
        states[side] = dict(model_id=item["model_id"], model_sha256=item["model_sha256"], states=decoded)
    last_response = None
    if step:
        item = record["last_response"]
        _fields(item, "step time inputs outputs high low")
        if type(item["step"]) is not int or item["step"] != step - 1 or type(item["time"]) not in (int, float) or item["time"] != time:
            raise EngineError("双轨最近响应与步号时间不一致")
        budget = [32 * 4 + 4096 * 16]
        inputs = _decode_array(item["inputs"], "<f4", budget)
        outputs = _decode_array(item["outputs"], "<f8", budget)
        if inputs.shape != (infos[0].input_dim,) or outputs.shape != (infos[0].output_dim,):
            raise EngineError("双轨最近请求或响应维数不符")
        sides = []
        for side in ("high", "low"):
            value = item[side]
            _fields(value, "outputs latency_us model_id model_sha256 binding_revision")
            if (any(value[key] != refs[side][key] for key in ("model_id", "model_sha256"))
                    or type(value["binding_revision"]) is not int or value["binding_revision"] != 1
                    or type(value["latency_us"]) not in (int, float) or not math.isfinite(value["latency_us"])
                    or value["latency_us"] < 0):
                raise EngineError("双轨最近响应身份或延迟无效")
            array = _decode_array(value["outputs"], "<f4", budget)
            if array.shape != outputs.shape:
                raise EngineError("双轨响应两侧维数不符")
            sides.append(StepResult(array, value["latency_us"], value["model_id"], value["model_sha256"], 1))
        weight = layer.weight(torch.tensor(time, dtype=torch.float64)).item()
        expected = weight * sides[0].outputs.astype(np.float64) + (1 - weight) * sides[1].outputs.astype(np.float64)
        if not np.array_equal(outputs, expected):
            raise EngineError("双轨最近混合响应不一致")
        last_response = ((step - 1, time, inputs.tobytes()), PairedStepResult(outputs, *sides))
    return dict(references=copy.deepcopy(refs), states=states, next_step=step,
                last_time=time, last_response=last_response)
