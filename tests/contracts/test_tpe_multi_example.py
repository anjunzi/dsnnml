"""Portable public example compiles without submitting or training."""

from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT, prepare_multi_tpe_order
from examples.api_integration.prepare_requests import build_requests


def test_generated_multi_order_has_frozen_data_and_explicit_vector_decision(tmp_path):
    requests = build_requests()
    body = MultiTPEOrderSubmit.model_validate(requests["tpe-multi-order.json"])
    (tmp_path / "compile-only").mkdir()
    compiled = prepare_multi_tpe_order(body.frozen_order(), tmp_path / "compile-only", "compile-only")
    assert compiled["internal_execution_contract"] == MULTI_CONTRACT
    assert compiled["spec"]["multi_objective"]["selection"]["priority"] == [
        "validation_standardized_mse", "trainable_parameter_count"]
    assert body.data_bindings == requests["production-order.json"]["data_bindings"]
    assert "hpo" not in requests["production-order.json"]["recipe_snapshot"]["nodes"][0]["parameters"]
    assert not list((tmp_path / "compile-only").iterdir())
