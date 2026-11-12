import copy

import pytest

from dsnnml.domain.gnn_incremental import validate_frozen_field_recipe
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.candidate_parent import CandidateParentError, candidate_recipe
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from dsnnml.service.schemas import IncrementalCandidateSubmit
from tests.service.test_gnn_candidate_contract import recipe


def body(interval):
    return dict(epochs=2, batch_size=4, lr=.001, seed=13, reason="test", gnn_checkpoint_interval_batches=interval)


@pytest.mark.parametrize("interval", [None, 0, 1, 3])
def test_recipe_option_is_explicit_and_preserves_parent(interval):
    parent = recipe()
    before = copy.deepcopy(parent)
    child = candidate_recipe({"recipe_snapshot": parent}, "parent", {}, body(interval))
    network = next(n for n in child["nodes"] if n["component"] == "GNNTopologyModel")
    assert network["parameters"].get("checkpoint_interval_batches", 0) == (interval or 0)
    assert parent == before
    validate_frozen_field_recipe(ModelGraph.from_dict(parent), ModelGraph.from_dict(child))
    ensure_candidate_device(child, "cpu")
    if interval:
        for device in ("auto", "cuda:0"):
            with pytest.raises(ComputeDeviceError):
                ensure_candidate_device(child, device)


@pytest.mark.parametrize("value", [True, -1, 1.5, "1"])
def test_schema_and_recipe_reject_invalid_interval(value):
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as error:
        IncrementalCandidateSubmit(gnn_checkpoint_interval_batches=value)
    assert any(item["loc"] == ("gnn_checkpoint_interval_batches",) for item in error.value.errors())
    with pytest.raises(CandidateParentError):
        candidate_recipe({"recipe_snapshot": recipe()}, "parent", {}, body(value))


def test_other_family_rejects_gnn_option_even_zero():
    source = {"nodes": [{"component": "LSTMBlackbox", "parameters": {}}]}
    with pytest.raises(CandidateParentError):
        candidate_recipe({"recipe_snapshot": source}, "parent", {}, body(0))


def test_retraining_removes_candidate_checkpoint_policy(tmp_path):
    from dsnnml.service.retraining import build_retraining_request
    from dsnnml.service.schemas import RetrainRequest
    from tests.service.test_gnn_snapshot_api import request

    order = request(tmp_path)
    order["order_id"] = "old-order"
    network = next(n for n in order["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    network["parameters"].update(incremental={"parent_job_id": "parent"}, batch_size=4, seed=13,
                                 checkpoint_interval_batches=1)
    before = copy.deepcopy(order)
    fresh, provenance = build_retraining_request({"job_id": "source", "device": "cpu"}, order, RetrainRequest())
    parameters = next(n["parameters"] for n in fresh.recipe_snapshot["nodes"] if n["component"] == "GNNTopologyModel")
    assert not {"incremental", "batch_size", "seed", "checkpoint_interval_batches"} & set(parameters)
    assert "network.checkpoint_interval_batches" in provenance["removed_parent_settings"]
    assert order == before
