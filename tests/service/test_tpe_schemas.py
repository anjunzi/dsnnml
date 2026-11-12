"""Prepared wire shape is not public execution permission or order approval."""

import copy

import pytest
from pydantic import ValidationError

from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_schemas import CNNTPEParameters
from tests.service.test_tpe_supervision import prepared


def spec():
    return {"sampler": "tpe", "search_space": {"lr": [0.001, 1], "batch_size": [1, 2]},
            "max_trials": 2, "timeout_seconds": 60, "seed": 0,
            "startup_trials": 2, "max_suggestions": 8, "max_reserved_epochs": 8}


def test_wire_validation_preserves_numeric_identity_and_input():
    source = spec()
    before = copy.deepcopy(source)
    result = CNNTPEParameters.model_validate(source).model_dump()
    assert result == before == source
    assert type(result["search_space"]["lr"][1]) is int
    assert type(result["timeout_seconds"]) is int
    source["timeout_seconds"] = 60.5
    assert type(CNNTPEParameters.model_validate(source).timeout_seconds) is float


@pytest.mark.parametrize("name,value", [
    ("sampler", "random"), ("workers", 2), ("max_trials", True), ("max_trials", 2.0),
    ("max_trials", 5), ("timeout_seconds", "60"), ("timeout_seconds", float("nan")),
    ("timeout_seconds", float("inf")), ("timeout_seconds", False), ("seed", -1),
    ("startup_trials", 0), ("max_suggestions", 1), ("max_reserved_epochs", 1),
    ("max_reserved_epochs", True), ("search_space", {"channels": [[2]]}),
    ("search_space", {"lr": [1, 1.0]}), ("search_space", {"batch_size": [True, 2]}),
    ("search_space", {"kernel_size": [2, 3]}), ("search_space", {"lr": (0.1, 0.2)}),
])
def test_wire_rejects_unsupported_or_coerced_inputs(name, value):
    source = spec()
    source[name] = value
    with pytest.raises(ValidationError):
        CNNTPEParameters.model_validate(source)


def test_missing_fields_and_chinese_schema_descriptions():
    source = spec()
    schema = CNNTPEParameters.model_json_schema()
    assert set(schema["required"]) == set(source)
    assert schema["additionalProperties"] is False
    space = schema["properties"]["search_space"]
    assert space["additionalProperties"] is False and space["minProperties"] == 1
    assert set(space["properties"]) == {"lr", "batch_size", "kernel_size", "component_definition"}
    assert space["properties"]["batch_size"]["items"]["maximum"] == 1024
    assert space["properties"]["kernel_size"]["items"]["enum"] == [1, 3, 5, 7]
    assert all(value["description_zh"] for value in space["properties"].values())
    for name in source:
        assert schema["properties"][name]["description_zh"] == schema["properties"][name]["description"]
        assert any("\u4e00" <= c <= "\u9fff" for c in schema["properties"][name]["description"])
        with pytest.raises(ValidationError):
            CNNTPEParameters.model_validate({k: v for k, v in source.items() if k != name})


def test_wire_does_not_replace_actual_epoch_budget_validation(tmp_path):
    order, _, root = prepared(tmp_path)
    node = order["recipe_snapshot"]["nodes"][0]
    node["parameters"]["hpo"] = spec()
    node["parameters"]["epochs"] = 1
    CNNTPEParameters.model_validate(node["parameters"]["hpo"])
    prepare_tpe_order(order, root, root.name)
    node["parameters"]["epochs"] = 5
    CNNTPEParameters.model_validate(node["parameters"]["hpo"])
    with pytest.raises(ValueError, match="epoch budget"):
        prepare_tpe_order(order, root, root.name)


def test_schema_explains_opt_in_and_fixed_architecture_search_limits():
    from dsnnml.service.tpe_schemas import TPEConfigurationPreview

    fields = CNNTPEParameters.model_json_schema()["properties"]
    assert "默认关闭" in fields["sampler"]["description_zh"]
    assert "固定自定义架构仅支持lr/batch_size" in fields["search_space"]["description_zh"]
    assert "不允许搜索" in fields["search_space"]["properties"]["kernel_size"]["description_zh"]
    assert "耗尽时失败" in fields["max_suggestions"]["description_zh"]
    description = TPEConfigurationPreview.model_json_schema()["properties"]["contract"]["description_zh"]
    assert "默认关闭" in description and "执行权" in description
