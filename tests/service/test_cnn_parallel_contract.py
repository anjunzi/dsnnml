"""Public opt-in parameter bounds, no training."""

import pytest

from dsnnml.domain.cnn_search import cnn_search_schema, plan_cnn_search
from tests.service.test_cnn_search import spec


@pytest.mark.parametrize("workers", [0, 3, True, 2.0, "2", None])
def test_invalid_worker_count_rejected(workers):
    with pytest.raises(ValueError, match="workers"):
        plan_cnn_search({"epochs": 1, "hpo": {**spec(), "workers": workers}})


def test_parallel_changes_execution_not_candidate_plan():
    serial = plan_cnn_search({"epochs": 1, "hpo": spec()})
    parallel = plan_cnn_search({"epochs": 1, "hpo": {**spec(), "workers": 2}})
    assert parallel == serial
    assert cnn_search_schema()["properties"]["workers"]["default"] == 1


def test_parallel_cap_counts_every_repeated_seed_evaluation():
    hpo = {**spec(), "workers": 2, "repetitions": {"training_seeds": list(range(9)),
        "aggregation": "mean", "delivery_seed": 0, "max_evaluations": 18}}
    with pytest.raises(ValueError, match="16 candidate evaluations"):
        plan_cnn_search({"epochs": 1, "hpo": hpo})
    hpo["workers"] = 1
    assert len(plan_cnn_search({"epochs": 1, "hpo": hpo})) == 18


@pytest.mark.parametrize("fault", ["gpu", "auto", "fmu", "composition"])
def test_submission_scope_is_rejected_before_dispatch(fault):
    from dsnnml.service.cnn_parallel_admission import validate_parallel_order

    order = {"requested_delivery_format": "onnx", "recipe_snapshot": {"nodes": [
        {"component": "CNNFieldEncoder", "parameters": {"hpo": {**spec(), "workers": 2}}}]}}
    device = "cpu"
    if fault in ("gpu", "auto"):
        device = "cuda" if fault == "gpu" else "auto"
    elif fault == "fmu":
        order["requested_delivery_format"] = "fmu"
    else:
        order["recipe_snapshot"]["nodes"].append({"component": "LSTMBlackbox"})
    with pytest.raises(ValueError, match="standalone CNN"):
        validate_parallel_order(order, device)
