"""Bounded, deterministic candidate planning for the first CNN search contract."""

import copy
import itertools
import json
import math
import random


def cnn_search_schema():
    from dsnnml.domain.cnn_architecture import cnn_definition_schema
    from dsnnml.domain.cnn_search_objectives import multi_objective_schema
    from dsnnml.domain.cnn_search_repetitions import repetitions_schema

    return {"type": "object", "additionalProperties": False,
        "required": ["search_space", "max_trials", "timeout_seconds", "seed"],
        "properties": {
            "workers": {"type": "integer", "enum": [1, 2], "default": 1,
                "description_zh": "候选并发进程数；默认1为串行，2为CPU隔离并行。并行恢复当前要求Windows监督凭据，候选总评估次数不超过16。"},
            "multi_objective": multi_objective_schema(),
            "repetitions": repetitions_schema(),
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
                    "component_definition": {"type": "array", "minItems": 1, "maxItems": 16,
                        "uniqueItems": True, "items": cnn_definition_schema(),
                        "description": "自定义CNN的完整已校验候选定义；须提供顶层component_definition，不可搜索channels/kernel_size。",
                        "description_zh": "架构候选列表；每项绑定独立组件身份、版本及摘要，逐项校验实际输入输出维度的参数量。"},
                }},
        }}


def plan_cnn_search(parameters):
    from dsnnml.domain.cnn_architecture import validate_cnn_design_parameters

    if "incremental" in parameters:
        raise ValueError("HPO and incremental training cannot be combined in this version")
    definition = validate_cnn_design_parameters(parameters)
    spec = parameters.get("hpo")
    required = {"search_space", "max_trials", "timeout_seconds", "seed"}
    if not isinstance(spec, dict) or not required <= set(spec) or set(spec) - required - {"repetitions", "multi_objective", "workers"}:
        raise ValueError("hpo requires search_space, max_trials, timeout_seconds and seed; optional repetitions/multi_objective")
    if type(spec.get("workers", 1)) is not int or spec.get("workers", 1) not in (1, 2):
        raise ValueError("hpo.workers must be 1 or 2")
    if "multi_objective" in spec:
        from dsnnml.domain.cnn_search_objectives import validate_multi_objective

        validate_multi_objective(spec["multi_objective"])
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
    seeds = None
    if "repetitions" in spec:
        from dsnnml.domain.cnn_search_repetitions import validate_repetitions

        seeds = validate_repetitions(spec["repetitions"], count, epochs)
    if spec.get("workers", 1) == 2 and count * (len(seeds) if seeds is not None else 1) > 16:
        raise ValueError("parallel hpo supports at most 16 candidate evaluations including repetitions")
    space = spec["search_space"]
    allowed = {"lr", "batch_size", "component_definition"} if definition else {"lr", "batch_size", "channels", "kernel_size"}
    if not isinstance(space, dict) or not space or set(space) - allowed:
        raise ValueError("hpo searches only " + ", ".join(sorted(allowed)))
    # A catalog identity/version must have exactly one meaning across this order.
    identities = {(definition["component_id"], definition["component_version"]): definition["definition_sha256"]} if definition else {}
    owned_space = copy.deepcopy(space)
    size = 1
    for name, choices in owned_space.items():
        if not isinstance(choices, list) or not 1 <= len(choices) <= 16:
            raise ValueError("hpo choices must be nonempty lists of at most 16 values")
        encoded = []
        for index, value in enumerate(choices):
            if name == "lr":
                valid = type(value) in (float, int) and math.isfinite(value) and 0 < value <= 1
            elif name == "batch_size":
                valid = type(value) is int and 1 <= value <= 1024
            elif name == "kernel_size":
                valid = type(value) is int and value in (1, 3, 5, 7)
            elif name == "component_definition":
                value = validate_cnn_design_parameters({**parameters, "component_definition": value})
                identity = (value["component_id"], value["component_version"])
                digest = value["definition_sha256"]
                if identity in identities and identities[identity] != digest:
                    raise ValueError("hpo component identity/version has conflicting definitions")
                identities[identity] = digest
                choices[index] = value
                valid = True
            else:
                valid = isinstance(value, list) and 1 <= len(value) <= 4 and all(type(v) is int and 1 <= v <= 128 for v in value)
            if not valid:
                raise ValueError("invalid bounded hpo choice: " + name)
            encoded.append(json.dumps(float(value) if name == "lr" else value, sort_keys=True))
        if len(set(encoded)) != len(encoded):
            raise ValueError("duplicate hpo choices: " + name)
        size *= len(choices)
    if size > 256 or count > size:
        raise ValueError("hpo candidate product must be <=256 and contain max_trials unique candidates")
    names = sorted(space)
    combinations = list(itertools.product(*(owned_space[name] for name in names)))
    random.Random(seed).shuffle(combinations)
    base = {name: value for name, value in parameters.items() if name != "hpo"}
    if definition:
        base["component_definition"] = definition
    candidates = [copy.deepcopy({**base, **dict(zip(names, values))}) for values in combinations[:count]]
    if "multi_objective" in spec:
        from dsnnml.domain.cnn_search_objectives import cnn_trainable_parameter_count

        for candidate in candidates:
            cnn_trainable_parameter_count(candidate)
    if seeds is not None:
        return [copy.deepcopy({**candidate, "seed": seed}) for candidate in candidates for seed in seeds]
    return candidates
