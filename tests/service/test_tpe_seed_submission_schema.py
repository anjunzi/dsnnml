"""Prepared seeded schema matches internal bounds without opening single-seed API."""

import copy

import pytest
from pydantic import ValidationError

from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_submission_schema import CNNSeededTPEParameters, SeededTPEOrderSubmit
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from tests.service.test_tpe_seed_order import order_fixture


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_mapping_preserves_order_and_compiles_without_data_reads(tmp_path, dimension):
    raw = order_fixture(tmp_path, dimension=dimension)
    raw.update(idempotency_key="seeded", created_by="external-team")
    before = copy.deepcopy(raw)
    model = SeededTPEOrderSubmit.model_validate(raw)
    frozen = model.frozen_order()
    compiled = prepare_seeded_tpe_order(frozen, tmp_path, "schema")
    assert compiled["planned_evaluations"] == 4 and compiled["planned_epochs"] == 8
    assert frozen["created_by"] == "external-team" and "idempotency_key" not in frozen
    assert raw == before
    frozen["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["repetitions"]["training_seeds"].append(9)
    assert raw == before
    with pytest.raises(ValidationError):
        TPEOrderSubmit.model_validate(raw)


@pytest.mark.parametrize("field,value", [("training_seeds", []), ("training_seeds", [3, 3]),
    ("training_seeds", [True]), ("training_seeds", [2**32]), ("training_seeds", "3"),
    ("aggregation", "best"), ("delivery_seed", 99), ("delivery_seed", True),
    ("max_evaluations", 3), ("max_evaluations", True), ("unexpected", 1)])
def test_invalid_repetitions_are_rejected_without_coercion(tmp_path, field, value):
    raw = order_fixture(tmp_path)
    hpo = raw["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["repetitions"][field] = value
    with pytest.raises(ValidationError):
        CNNSeededTPEParameters.model_validate(hpo)


def test_schema_contains_chinese_contract_and_epoch_product_gate(tmp_path):
    schema = CNNSeededTPEParameters.model_json_schema()
    repetition = schema["properties"]["repetitions"]
    assert repetition["additionalProperties"] is False
    assert set(repetition["required"]) == {"training_seeds", "aggregation", "delivery_seed", "max_evaluations"}
    for value in repetition["properties"].values():
        assert value["description_zh"]
    assert schema["properties"]["max_reserved_epochs"]["description_zh"]
    hpo = order_fixture(tmp_path)["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["max_reserved_epochs"] = 3
    with pytest.raises(ValidationError):
        CNNSeededTPEParameters.model_validate(hpo)


def test_order_compiler_still_enforces_actual_epochs_after_schema_passes(tmp_path):
    raw = order_fixture(tmp_path)
    raw["idempotency_key"] = "context-budget"
    hpo = raw["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["max_reserved_epochs"] = 4  # Covers one epoch per evaluation, not actual two epochs.
    model = SeededTPEOrderSubmit.model_validate(raw)
    with pytest.raises(ValueError, match="epoch budget"):
        prepare_seeded_tpe_order(model.frozen_order(), tmp_path, "schema")
