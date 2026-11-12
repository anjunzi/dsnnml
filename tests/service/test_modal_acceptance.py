import pytest

from dsnnml.service.acceptance import (
    AcceptanceCriteriaError,
    acceptance_metric_catalog,
    evaluate_acceptance,
    normalize_acceptance_criteria,
)


def criterion(**changes):
    return dict(criterion_id="modal-improvement", metric="modal_recovered_energy_fraction",
                operator="gte", threshold=0, scope="end_to_end", unit="1", required=True, **changes)


@pytest.mark.parametrize("actual,status", [(0.25, "passed"), (-0.2, "failed"), (None, "error")])
def test_modal_fraction_from_actual_summary_path(actual, status):
    result = evaluate_acceptance([criterion()], {"evaluation": {"recovered_energy_fraction": actual}})
    assert result["status"] == status
    assert result["publishable"] is (status == "passed")


def test_modal_fraction_contract_is_dimensionless_and_not_generic_energy():
    entry = next(item for item in acceptance_metric_catalog()["metrics"]
                 if item["metric"] == "modal_recovered_energy_fraction")
    assert entry["fixed_unit"] == "1" and entry["operator"] == "gte"
    assert entry["supported_scopes"] == ["end_to_end"]
    assert evaluate_acceptance([criterion()], {"energy_captured": 1.0})["status"] == "error"
    rule = criterion()
    rule["scope"] = "output.mode_1"
    with pytest.raises(AcceptanceCriteriaError):
        normalize_acceptance_criteria([rule])
