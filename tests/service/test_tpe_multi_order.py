import copy

import pytest

from dsnnml.service.tpe_order_contract import (
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit
from tests.service.test_tpe_architecture_order import architecture_order
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_internal_multi_compiler_binds_policy_without_public_admission(tmp_path, dimension):
    order = architecture_order(tmp_path, dimension)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    before = copy.deepcopy(order)
    root = tmp_path / "run"
    result = prepare_multi_tpe_order(order, root, "run")
    assert result["internal_execution_contract"] == MULTI_CONTRACT
    assert result["spec"]["version"] == "finite-tpe-multi-objective-replay-v1"
    assert result["planned_epochs"] == result["planned_evaluations"] * result["parameters"]["epochs"]
    assert order == before and not list(root.iterdir())
    with pytest.raises(ValueError):
        prepare_tpe_order(order, root, "run")
    with pytest.raises(ValueError):
        TPEOrderSubmit.model_validate({**order, "idempotency_key": "multi"})
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"]["selection"]["priority"].reverse()
    changed = prepare_multi_tpe_order(order, root, "run")
    assert changed["order_fingerprint"] != result["order_fingerprint"]
