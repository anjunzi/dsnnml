"""CNN finite-search repetition contract shared by planning and reporting."""


def repetitions_schema():
    return {"type": "object", "additionalProperties": False,
            "required": ["training_seeds", "aggregation", "delivery_seed", "max_evaluations"],
            "description_zh": "每个候选使用相同种子列表；覆盖节点seed。选优用聚合验证损失，交付种子必须事先指定。",
            "properties": {
                "training_seeds": {"type": "array", "minItems": 1, "maxItems": 16,
                    "uniqueItems": True, "items": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1},
                    "description_zh": "有序训练种子，每个候选逐个独立训练；不是搜索顺序种子。"},
                "aggregation": {"type": "string", "enum": ["mean", "worst"],
                    "description_zh": "mean取均值，worst取最大验证损失；都越小越好。"},
                "delivery_seed": {"type": "integer", "minimum": 0, "maximum": 2**32 - 1,
                    "description_zh": "选中候选交付的训练种子，必须属于training_seeds，不按结果挑种子。"},
                "max_evaluations": {"type": "integer", "minimum": 1, "maximum": 256,
                    "description_zh": "候选数乘种子数的显式次数额度；仍须满足累计256轮训练预算。"}}}


def validate_repetitions(raw, candidate_count, epochs):
    if not isinstance(raw, dict) or set(raw) != {
        "training_seeds", "aggregation", "delivery_seed", "max_evaluations"
    }:
        raise ValueError("hpo.repetitions requires training_seeds, aggregation, delivery_seed, max_evaluations")
    seeds = raw["training_seeds"]
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 16 or any(
        type(s) is not int or not 0 <= s < 2**32 for s in seeds
    ) or len(set(seeds)) != len(seeds):
        raise ValueError("hpo.repetitions.training_seeds must be 1..16 unique uint32 integers")
    if raw["aggregation"] not in ("mean", "worst"):
        raise ValueError("hpo.repetitions.aggregation must be mean or worst")
    if type(raw["delivery_seed"]) is not int or raw["delivery_seed"] not in seeds:
        raise ValueError("hpo.repetitions.delivery_seed must belong to training_seeds")
    limit = raw["max_evaluations"]
    if type(limit) is not int or not 1 <= limit <= 256 or candidate_count * len(seeds) > limit:
        raise ValueError("hpo.repetitions candidate/seed product exceeds max_evaluations")
    if candidate_count * len(seeds) * epochs > 256:
        raise ValueError("hpo total training budget including seeds must not exceed 256 epochs")
    return list(seeds)
