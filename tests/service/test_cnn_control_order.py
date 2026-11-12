"""Strict public wire contract and pure planning; planning grants no execution."""

from copy import deepcopy
from dataclasses import FrozenInstanceError

import pytest

from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_plan import read_control_plan
from dsnnml.service.cnn_control_schemas import CNNTrainingControl
from dsnnml.service.schemas import ProductionOrderSubmit
from tests.service.test_cnn_control_authority import prepared


def order_fixture(tmp_path):
    _, record, plan, _ = prepared(tmp_path)
    order = deepcopy(record["order"])
    value = read_control_plan(plan)
    order["training_control"] = {"node_id": "cnn", "budget_seconds": 30,
        "control": {key: value["initial"][key] for key in ("warmup", "interval", "minimum", "maximum", "fallback")},
        "policy_reference": value["policy_reference"]}
    return order


def test_plan_uses_recipe_defaults_and_stable_order_budget_identity(tmp_path):
    order = order_fixture(tmp_path)
    before = deepcopy(order)
    first = plan_order_control(order, device="cpu")
    assert first == plan_order_control(order, device="cpu")
    assert first.node_id == "cnn" and first.budget_seconds == 30 and first.plan.training_ready is False
    with pytest.raises(FrozenInstanceError):
        first.budget_seconds = 40
    assert order == before
    order["order_id"] = "another-order"
    assert read_control_plan(first.plan)["budget_id"] != read_control_plan(
        plan_order_control(order, device="cpu").plan)["budget_id"]


def test_public_control_bounds_match_executor_strict_interval(tmp_path):
    control = order_fixture(tmp_path)["training_control"]
    control["control"]["maximum"] = control["control"]["minimum"]
    with pytest.raises(ValueError, match="严格小于"):
        CNNTrainingControl.model_validate(control)


def test_frontend_control_snapshot_paths_match_public_schema():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    snapshot = json.loads((root / "design/前端参数清单.json").read_text(encoding="utf-8"))
    group = snapshot["cnn_training_control_parameters"]
    schema = CNNTrainingControl.model_json_schema()
    def leaves(node, prefix):
        if "$ref" in node:
            node = schema["$defs"][node["$ref"].split("/")[-1]]
        if "properties" not in node:
            return {prefix}
        return set().union(*(leaves(value, prefix + "." + key) for key, value in node["properties"].items()))
    actual = [item["path"] for item in group["parameters"]]
    assert len(actual) == len(set(actual))
    assert set(actual) == leaves(schema, "training_control")
    assert group["request_path"] == "training_control"
    assert (root / "design" / group["guide"]).is_file()
    assert all(item["name_zh"] and item["range"] and item["recommended_value"] and item["description_zh"]
               for item in group["parameters"])


@pytest.mark.parametrize("field,value", [
    ("budget_seconds", True), ("budget_seconds", "30"), ("budget_seconds", 0), ("budget_seconds", 3601),
    ("node_id", "other"), ("qualified", True), ("policy_path", "arbitrary.onnx")])
def test_bad_control_never_falls_back_to_ordinary_training(tmp_path, field, value):
    order = order_fixture(tmp_path)
    order["training_control"][field] = value
    with pytest.raises(ValueError):
        plan_order_control(order, device="cpu")


@pytest.mark.parametrize("field,value", [
    ("warmup", True), ("interval", "1"), ("minimum", float("nan")), ("maximum", float("inf")),
    ("maximum", .00001), ("epochs", 3), ("lr", .001), ("warmup", 3)])
def test_strict_values_and_recipe_conflicts(tmp_path, field, value):
    order = order_fixture(tmp_path)
    order["training_control"]["control"][field] = value
    with pytest.raises(ValueError):
        plan_order_control(order, device="cpu")


def test_omitted_and_null_have_different_meaning(tmp_path):
    order = order_fixture(tmp_path)
    del order["training_control"]
    assert plan_order_control(order, device="cpu") is None
    order["training_control"] = None
    with pytest.raises(ValueError):
        plan_order_control(order, device="cpu")


@pytest.mark.parametrize("fault", ["device", "format", "hpo", "initialization"])
def test_unsupported_execution_scope_rejected(tmp_path, fault):
    order = order_fixture(tmp_path)
    if fault == "format":
        order["requested_delivery_format"] = "bundle"
    elif fault == "hpo":
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {}
    elif fault == "initialization":
        order["initialization_policy"] = "import_onnx"
    with pytest.raises(ValueError):
        plan_order_control(order, device="cuda" if fault == "device" else "cpu")


def test_chinese_field_descriptions_and_public_gate_remain_explicit(tmp_path):
    schema = CNNTrainingControl.model_json_schema()
    for definition in [schema, *schema["$defs"].values()]:
        assert definition["additionalProperties"] is False
        for field in definition["properties"].values():
            assert any("\u4e00" <= char <= "\u9fff" for char in field["description"])
    order = order_fixture(tmp_path)
    order["name"] = "not submitted"
    assert ProductionOrderSubmit.model_validate(order).training_control.node_id == "cnn"
    assert "training_control" in ProductionOrderSubmit.model_json_schema()["properties"]
    order["training_control"] = None
    with pytest.raises(ValueError, match="training_control"):
        ProductionOrderSubmit.model_validate(order)


def test_authority_rechecks_order_control_not_separate_caller_plan(tmp_path):
    from dsnnml.service.cnn_control_authority import reconstruct_control_request
    from tests.service.test_cnn_control_registry import changed

    repo, record, original, save = prepared(tmp_path)
    value = read_control_plan(original)
    record["order"]["training_control"] = {"node_id": "cnn", "budget_seconds": 30,
        "control": {key: value["initial"][key] for key in ("warmup", "interval", "minimum", "maximum", "fallback")},
        "policy_reference": value["policy_reference"]}
    save()
    plan = plan_order_control(record["order"], device="cpu").plan
    assert reconstruct_control_request(repo, tmp_path, "root", plan)["training_ready"] is False
    with pytest.raises(ValueError, match="differs from frozen order"):
        reconstruct_control_request(repo, tmp_path, "root", changed(plan, budget="other"))
