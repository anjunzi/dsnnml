"""Pure candidate-parent order binding checks; no training or dispatch."""

import pytest

from dsnnml.service.sac_candidate_order import prepare_sac_candidate_order
from dsnnml.service.sac_candidate_parent_contract import (
    candidate_parent_contract,
    check_candidate_initialization,
)
from tests.service.test_sac_candidate_order import inputs  # noqa: F401


def test_owned_request_and_bounded_lineage(inputs):  # noqa: F811
    order = prepare_sac_candidate_order(*inputs, idempotency_key="parent")['order']
    parameters, spec = candidate_parent_contract(order)
    assert "incremental" not in parameters and parameters["episodes"] == 2
    identity = dict(contract="sac-candidate-initialization-v1", parent_training_id=spec["parent_order_id"],
        parent_weights_sha256=spec["observed_hashes"]["selected_content"], parent_selected_episode=1,
        parent_environment_sha256="a" * 64)
    assert check_candidate_initialization(identity, spec) == identity
    identity["parent_weights_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        check_candidate_initialization(identity, spec)


@pytest.mark.parametrize("fault", ["contract", "extra", "self", "hash", "runtime", "request", "seed", "delivery"])
def test_invalid_owned_candidate_contract(inputs, fault):  # noqa: F811
    order = prepare_sac_candidate_order(*inputs, idempotency_key="parent")["order"]
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    spec = parameters["incremental"]
    if fault == "contract":
        spec["contract"] = "other"
    elif fault == "extra":
        spec["ancestor"] = {}
    elif fault == "self":
        spec["parent_order_id"] = order["order_id"]
    elif fault == "hash":
        spec["observed_hashes"].pop("model")
    elif fault == "runtime":
        spec["runtime"]["device"] = "cuda"
    elif fault == "request":
        spec["request_sha256"] = "0" * 64
    elif fault == "seed":
        parameters["seed"] += 1
    else:
        order["delivery_options"]["onnx_simplify"] = True
    with pytest.raises(ValueError):
        candidate_parent_contract(order)
