"""Public vector request mapping; schema validity never grants admission permission."""

from typing import Any, ClassVar, Dict, Type

from pydantic import Field, model_validator

from dsnnml.domain.cnn_search_objectives import multi_objective_schema, validate_multi_objective
from dsnnml.service.tpe_schemas import CNNTPEParameters
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit


def _objective_schema():
    schema = multi_objective_schema()

    def describe(value):
        if isinstance(value, dict):
            if "description" in value:
                value["description_zh"] = value["description"]
            for child in value.values():
                describe(child)
        elif isinstance(value, list):
            for child in value:
                describe(child)

    # Keep the field's TPE-specific description; enrich the shared child schema
    # without changing the domain's validation or other API consumers.
    schema.pop("description", None)
    describe(schema)
    return schema


class CNNMultiTPEParameters(CNNTPEParameters):
    """Reuse bounded search validation with an explicit vector decision policy."""

    multi_objective: Dict[str, Any] = Field(..., json_schema_extra=_objective_schema(),
        description="验证标准化MSE与可训练参数量均最小化；必须预先明确交付优先级，不等于延迟或显存优化。")

    @model_validator(mode="before")
    @classmethod
    def validate_existing_contract(cls, value):
        if not isinstance(value, dict) or "multi_objective" not in value:
            raise ValueError("多目标TPE必须显式提供multi_objective")
        CNNTPEParameters.model_validate({key: item for key, item in value.items() if key != "multi_objective"})
        validate_multi_objective(value["multi_objective"])
        return value


class MultiTPEOrderSubmit(TPEOrderSubmit):
    """Preserve the ordinary order fields; compilation remains separately required."""

    _hpo_model: ClassVar[Type[CNNTPEParameters]] = CNNMultiTPEParameters
