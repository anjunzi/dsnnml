import copy

import pytest

from dsnnml.domain.cnn_update import cnn_update_modules, validate_cnn_update_policy
from dsnnml.domain.incremental import validate_incremental
from dsnnml.service.candidate_parent import CandidateParentError, candidate_recipe
from tests.domain.test_cnn_architecture import definition


def policy(mode="head_only", statistics="freeze", modules=None):
    return {"mode": mode, "modules": [] if modules is None else modules, "batch_norm_statistics": statistics}


@pytest.mark.parametrize("value", [None, {}, [], {"mode": "all"},
    policy("unknown"), policy(statistics="reinitialize"), policy(modules=["head"]),
    policy("selected_modules"), policy("selected_modules", modules=["blocks.00"]),
    policy("selected_modules", modules=["conv.0"]), policy("selected_modules", modules=["head", "head"]),
    policy("selected_modules", modules=[True]), policy("selected_modules", modules="head"),
    {**policy(), "extra": True}, policy("selected_modules", modules=["blocks.2"]),
])
def test_invalid_selection(value):
    with pytest.raises(ValueError):
        validate_cnn_update_policy(value, {"channels": [4, 8]})


def test_semantic_modules_track_actual_structure_not_fixed_offsets():
    assert cnn_update_modules({"channels": [4, 8]}) == {
        "blocks.0": ["conv.0", "conv.1", "conv.2"], "blocks.1": ["conv.3", "conv.4", "conv.5"], "head": ["head"]}
    params = {"component_definition": definition(), "input_variables": ["x"], "output_variables": ["y"]}
    assert cnn_update_modules(params)["blocks.1"] == ["conv.3", "conv.4"]


@pytest.mark.parametrize("component", ["LSTMBlackbox", "TransformerAnomalyDetector", "GNNTopologyModel", "FieldSurrogate"])
def test_other_components_cannot_silently_ignore_policy(component):
    spec = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
            "reason": "test", "update_policy": policy()}
    with pytest.raises(ValueError, match="only for CNN"):
        validate_incremental(spec, component=component)
    order = {"recipe_snapshot": {"nodes": [{"component": component, "parameters": {}}]}}
    body = {"reason": "test", "epochs": 1, "batch_size": 4, "lr": .001, "seed": 42, "cnn_update_policy": policy()}
    with pytest.raises(CandidateParentError):
        candidate_recipe(order, "parent", {}, body)


def test_new_candidate_does_not_inherit_old_update_policy():
    order = {"recipe_snapshot": {"nodes": [{"component": "CNNFieldEncoder", "parameters": {
        "channels": [4], "incremental": {"update_policy": policy()}}}]}}
    before = copy.deepcopy(order)
    body = {"reason": "test", "epochs": 1, "batch_size": 4, "lr": .001, "seed": 42}
    assert "update_policy" not in candidate_recipe(order, "parent", {}, body)["nodes"][0]["parameters"]["incremental"]
    assert order == before
