"""Public Joint batch settings are explicit, CPU-only and recipe scoped."""

from copy import deepcopy

import pytest

from dsnnml.domain.joint_incremental import validate_frozen_joint_recipe
from dsnnml.domain.recovery_capabilities import recovery_capabilities
from dsnnml.service.candidate_parent import CandidateParentError, candidate_recipe
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from dsnnml.service.schemas import IncrementalCandidateSubmit
from tests.service.test_joint_temporal import request


class Artifact:
    def to_dict(self):
        return {}


@pytest.mark.parametrize("interval", [None, 0, 1, 99])
def test_joint_recipe_interval_maps_without_changing_parent(interval):
    parent = request(Artifact())["recipe_snapshot"]
    before = deepcopy(parent)
    child = candidate_recipe({"recipe_snapshot": parent}, "parent",
        {"checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64},
        dict(epochs=2, batch_size=7, lr=.001, seed=42, reason="test", joint_checkpoint_interval_batches=interval))
    _, budget, _ = validate_frozen_joint_recipe(parent, child)
    assert parent == before and budget.get("checkpoint_interval_batches", 0) == (interval or 0)
    from dsnnml.domain.joint_incremental import _profile
    profile, _ = _profile(child, candidate=True)
    assert recovery_capabilities(profile)["nodes"][0]["granularities"] == (
        ["completed_batch"] if interval else ["completed_epoch"])
    if interval:
        for device in ("auto", "cuda:0"):
            with pytest.raises(ComputeDeviceError):
                ensure_candidate_device(child, device)


@pytest.mark.parametrize("component", ["LSTMBlackbox", "CNNFieldEncoder", "GNNTopologyModel", "FieldSurrogate"])
@pytest.mark.parametrize("interval", [0, 1])
def test_other_family_rejects_joint_option(component, interval):
    raw = request(Artifact())["recipe_snapshot"]
    raw["nodes"][0]["component"] = component
    with pytest.raises(CandidateParentError):
        candidate_recipe({"recipe_snapshot": raw}, "parent", {}, {"joint_checkpoint_interval_batches": interval})


@pytest.mark.parametrize("value", [True, -1, "1", 1.5])
def test_request_rejects_invalid_joint_interval(value):
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as error:
        IncrementalCandidateSubmit(joint_checkpoint_interval_batches=value)
    assert any(item["loc"] == ("joint_checkpoint_interval_batches",) for item in error.value.errors())


@pytest.mark.parametrize("requested,expected", [(None, 3), (0, 0), (2, 2)])
def test_candidate_inherits_or_explicitly_changes_parent_interval(requested, expected):
    parent = request(Artifact())["recipe_snapshot"]
    parent["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 3
    child = candidate_recipe({"recipe_snapshot": parent}, "parent",
        {"checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64},
        dict(epochs=2, batch_size=7, lr=.001, seed=42, reason="test", joint_checkpoint_interval_batches=requested))
    _, budget, _ = validate_frozen_joint_recipe(parent, child)
    assert budget["checkpoint_interval_batches"] == expected
    assert parent["nodes"][0]["parameters"]["checkpoint_interval_batches"] == 3
