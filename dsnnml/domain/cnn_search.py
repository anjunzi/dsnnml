"""Bounded, deterministic candidate planning for the first CNN search contract."""

import itertools
import json
import math
import random


def cnn_search_schema():
    return {"type": "object", "additionalProperties": False,
        "required": ["search_space", "max_trials", "timeout_seconds", "seed"],
        "properties": {
            "max_trials": {"type": "integer", "minimum": 1, "maximum": 16, "description": "实际执行候选数；不得大于候选组合数。"},
            "timeout_seconds": {"type": "number", "minimum": 1, "maximum": 3600, "description": "整个搜索及交付的协作时间预算；不是操作系统硬限额。"},
            "seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1, "description": "候选顺序种子，不覆盖网络训练种子。"},
            "search_space": {"type": "object", "minProperties": 1, "additionalProperties": False,
                "description": "有限候选列表；乘积不超过256，实际候选数×每候选epochs不超过256。",
                "properties": {
                    "lr": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                           "items": {"type": "number", "exclusiveMinimum": 0, "maximum": 1}},
                    "batch_size": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                                   "items": {"type": "integer", "minimum": 1, "maximum": 1024}},
                    "kernel_size": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                                    "items": {"type": "integer", "enum": [1, 3, 5, 7]}},
                    "channels": {"type": "array", "minItems": 1, "maxItems": 16, "uniqueItems": True,
                                 "items": {"type": "array", "minItems": 1, "maxItems": 4,
                                           "items": {"type": "integer", "minimum": 1, "maximum": 128}}},
                }},
        }}


def plan_cnn_search(parameters):
    spec = parameters.get("hpo")
    if not isinstance(spec, dict) or set(spec) != {"search_space", "max_trials", "timeout_seconds", "seed"}:
        raise ValueError("hpo requires search_space, max_trials, timeout_seconds and seed only")
    count, seconds, seed = spec["max_trials"], spec["timeout_seconds"], spec["seed"]
    if type(count) is not int or not 1 <= count <= 16:
        raise ValueError("hpo.max_trials must be an integer in [1,16]")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 1 <= seconds <= 3600:
        raise ValueError("hpo.timeout_seconds must be finite and in [1,3600]")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("hpo.seed must be an integer in [0,2**32)")
    epochs = parameters.get("epochs", 20)
    if type(epochs) is not int or not 1 <= epochs or epochs * count > 256:
        raise ValueError("hpo total training budget must not exceed 256 epochs")
    space = spec["search_space"]
    if not isinstance(space, dict) or not space or set(space) - {"lr", "batch_size", "channels", "kernel_size"}:
        raise ValueError("hpo searches only lr, batch_size, channels and kernel_size")
    size = 1
    for name, choices in space.items():
        if not isinstance(choices, list) or not 1 <= len(choices) <= 16:
            raise ValueError("hpo choices must be nonempty lists of at most 16 values")
        encoded = []
        for value in choices:
            if name == "lr":
                valid = type(value) in (float, int) and math.isfinite(value) and 0 < value <= 1
            elif name == "batch_size":
                valid = type(value) is int and 1 <= value <= 1024
            elif name == "kernel_size":
                valid = type(value) is int and value in (1, 3, 5, 7)
            else:
                valid = isinstance(value, list) and 1 <= len(value) <= 4 and all(type(v) is int and 1 <= v <= 128 for v in value)
            if not valid:
                raise ValueError("invalid bounded hpo choice: " + name)
            encoded.append(json.dumps(float(value) if name == "lr" else value))
        if len(set(encoded)) != len(encoded):
            raise ValueError("duplicate hpo choices: " + name)
        size *= len(choices)
    if size > 256 or count > size:
        raise ValueError("hpo candidate product must be <=256 and contain max_trials unique candidates")
    names = sorted(space)
    combinations = list(itertools.product(*(space[name] for name in names)))
    random.Random(seed).shuffle(combinations)
    base = {name: value for name, value in parameters.items() if name != "hpo"}
    return [{**base, **dict(zip(names, values))} for values in combinations[:count]]
