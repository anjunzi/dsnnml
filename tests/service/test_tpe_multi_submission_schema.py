"""Independent vector request contract, not HTTP admission or execution."""

import copy

import pytest
from pydantic import ValidationError

from dsnnml.service.tpe_order_contract import MULTI_CONTRACT, prepare_multi_tpe_order
from tests.service.test_tpe_architecture_order import architecture_order
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_vector_request_preserves_frozen_order_and_compiler_identity(tmp_path, dimension):
    from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit

    raw = architecture_order(tmp_path, dimension)
    raw["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    raw.update(idempotency_key="vector", created_by="external-team")
    raw["data_bindings"]["cnn.training_data"]["uri"] = (tmp_path / "not-materialized.npz").as_uri()
    original = copy.deepcopy(raw)
    request = MultiTPEOrderSubmit.model_validate(raw)
    frozen = request.frozen_order()
    assert frozen == {"acceptance_criteria": [], "initialization_policy": "runtime_policy",
                      **{key: value for key, value in original.items() if key != "idempotency_key"}}
    result = prepare_multi_tpe_order(frozen, tmp_path / "run", "run")
    assert result["internal_execution_contract"] == MULTI_CONTRACT
    assert result["spec"]["multi_objective"] == specification()["multi_objective"]
    assert raw == original and not list((tmp_path / "run").iterdir())
    frozen["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"]["selection"]["priority"].reverse()
    assert raw == original


def test_vector_schema_explains_both_objectives_and_decision_in_chinese():
    from dsnnml.service.tpe_multi_submission_schema import CNNMultiTPEParameters

    schema = CNNMultiTPEParameters.model_json_schema()["properties"]["multi_objective"]
    assert "显存" in schema["description_zh"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"objectives", "selection"}
    assert schema["properties"]["objectives"]["description_zh"]
    decision = schema["properties"]["selection"]
    assert decision["description_zh"] and decision["additionalProperties"] is False
    for value in decision["properties"].values():
        assert value["description_zh"]


@pytest.mark.parametrize("field,value", [
    ("objectives", []), ("objectives", ["validation_standardized_mse"] * 2),
    ("objectives", ["latency", "trainable_parameter_count"]),
    ("objectives", [True, "trainable_parameter_count"]),
    ("objectives", ("validation_standardized_mse", "trainable_parameter_count")),
    ("selection", None), ("selection", {}),
    ("selection", {"strategy": "weighted", "priority": ["validation_standardized_mse", "trainable_parameter_count"]}),
    ("selection", {"strategy": "lexicographic", "priority": ["validation_standardized_mse"] * 2}),
    ("selection", {"strategy": "lexicographic", "priority": ["validation_standardized_mse", "trainable_parameter_count"], "extra": 1}),
    ("unknown", True),
])
def test_vector_policy_rejects_unsupported_or_coerced_values(tmp_path, field, value):
    from dsnnml.service.tpe_multi_submission_schema import CNNMultiTPEParameters

    hpo = architecture_order(tmp_path)["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["multi_objective"] = specification()["multi_objective"]
    hpo["multi_objective"][field] = value
    with pytest.raises(ValidationError):
        CNNMultiTPEParameters.model_validate(hpo)


@pytest.mark.parametrize("field,value", [
    ("seed", True), ("timeout_seconds", True), ("max_reserved_epochs", 1),
    ("max_suggestions", 1), ("repetitions", {}), ("unexpected", 1),
])
def test_vector_parameters_preserve_existing_strict_bounds(tmp_path, field, value):
    from dsnnml.service.tpe_multi_submission_schema import CNNMultiTPEParameters

    hpo = architecture_order(tmp_path)["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["multi_objective"] = specification()["multi_objective"]
    hpo[field] = value
    with pytest.raises(ValidationError):
        CNNMultiTPEParameters.model_validate(hpo)


def test_vector_order_does_not_open_scalar_or_seeded_contracts(tmp_path):
    from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit
    from dsnnml.service.tpe_seed_submission_schema import SeededTPEOrderSubmit
    from dsnnml.service.tpe_submission_schema import TPEOrderSubmit

    raw = architecture_order(tmp_path)
    raw["idempotency_key"] = "isolated"
    with pytest.raises(ValidationError):
        MultiTPEOrderSubmit.model_validate(raw)
    raw["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    MultiTPEOrderSubmit.model_validate(raw)
    for model in (TPEOrderSubmit, SeededTPEOrderSubmit):
        with pytest.raises(ValidationError):
            model.model_validate(raw)


def test_vector_schema_does_not_replace_actual_order_epoch_budget_check(tmp_path):
    from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit

    raw = architecture_order(tmp_path)
    raw["idempotency_key"] = "budget"
    parameters = raw["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["epochs"] = 2
    parameters["hpo"].update(max_reserved_epochs=2, multi_objective=specification()["multi_objective"])
    request = MultiTPEOrderSubmit.model_validate(raw)
    with pytest.raises(ValueError, match="epoch budget"):
        prepare_multi_tpe_order(request.frozen_order(), tmp_path / "run", "run")
