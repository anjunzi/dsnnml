"""Prepared seeded root contract; importing this module enables no HTTP route."""

from typing import Any, ClassVar, Dict, Type

from pydantic import Field, model_validator

from dsnnml.domain.cnn_search_repetitions import repetitions_schema, validate_repetitions
from dsnnml.service.tpe_schemas import CNNTPEParameters
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit


class CNNSeededTPEParameters(CNNTPEParameters):
    """Context-free repeated-seed bounds; actual order epochs remain compiler-owned."""

    repetitions: Dict[str, Any] = Field(..., json_schema_extra=repetitions_schema(),
        description="每个候选使用同一有序训练种子列表独立训练；按聚合验证损失选优，按预先固定的交付种子导出。不是并行训练或自动挑选表现最好的种子。")
    max_reserved_epochs: int = Field(..., strict=True, ge=1, le=256,
        description="所有候选与训练种子的累计预留训练轮数上限，1～256；完整订单要求epochs×max_trials×种子数不超过此值，续训不得重置。")

    @model_validator(mode="before")
    @classmethod
    def validate_existing_contract(cls, value):
        if not isinstance(value, dict) or "repetitions" not in value:
            raise ValueError("多种子TPE必须显式提供repetitions")
        CNNTPEParameters.model_validate({k: v for k, v in value.items() if k != "repetitions"})
        seeds = validate_repetitions(value["repetitions"], value["max_trials"], 1)
        if value["max_trials"] * len(seeds) > value["max_reserved_epochs"]:
            raise ValueError("多种子TPE累计epoch预算至少覆盖每个候选的全部种子")
        return value


class SeededTPEOrderSubmit(TPEOrderSubmit):
    """Root only; no retry request, route or operator enablement is implied."""

    _hpo_model: ClassVar[Type[CNNTPEParameters]] = CNNSeededTPEParameters
