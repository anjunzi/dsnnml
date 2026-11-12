"""Internal seeded compilation is not public admission or model training."""

import copy

import pytest

from dsnnml.service.tpe_order_contract import (
    SEEDED_CONTRACT,
    prepare_seeded_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from tests.service.test_tpe_architecture_order import architecture_order


def order_fixture(tmp_path, dimension=2):
    order = architecture_order(tmp_path, dimension)
    hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["repetitions"] = dict(training_seeds=[3, 7], aggregation="mean", delivery_seed=7, max_evaluations=4)
    hpo["max_reserved_epochs"] = 8
    return order


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_internal_compile_binds_complete_policy_without_public_admission(tmp_path, dimension):
    order = order_fixture(tmp_path, dimension)
    before = copy.deepcopy(order)
    root = tmp_path / "run"
    assert not list(root.iterdir())
    result = prepare_seeded_tpe_order(order, root, "run")
    assert result["internal_execution_contract"] == SEEDED_CONTRACT
    assert result["planned_evaluations"] == 4 and result["planned_epochs"] == 8
    assert "hpo" not in result["context"].parameters
    assert order == before and not list(root.iterdir())
    with pytest.raises(ValueError):
        prepare_tpe_order(order, root, "run")
    with pytest.raises(ValueError):
        TPEOrderSubmit.model_validate({**order, "idempotency_key": "seeded"})
    result["repetitions"]["training_seeds"].append(9)
    assert order == before


@pytest.mark.parametrize("field,value", [("training_seeds", [3, 3]), ("training_seeds", [True, 7]),
                                        ("delivery_seed", 9), ("aggregation", "best"), ("max_evaluations", 3)])
def test_bad_policy_rejects_before_writes(tmp_path, field, value):
    order = order_fixture(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["repetitions"][field] = value
    with pytest.raises(ValueError):
        prepare_seeded_tpe_order(order, tmp_path / "run", "run")
    assert not list((tmp_path / "run").iterdir())


def test_budget_includes_all_seeds_and_policy_changes_identity(tmp_path):
    order = order_fixture(tmp_path)
    root = tmp_path / "run"
    initial = prepare_seeded_tpe_order(order, root, "run")
    hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
    hpo["max_reserved_epochs"] = 7
    with pytest.raises(ValueError, match="epoch budget"):
        prepare_seeded_tpe_order(order, root, "run")
    hpo["max_reserved_epochs"] = 8
    hpo["repetitions"]["delivery_seed"] = 3
    changed = prepare_seeded_tpe_order(order, root, "run")
    assert initial["order_fingerprint"] != changed["order_fingerprint"]
    assert not list(root.iterdir())
