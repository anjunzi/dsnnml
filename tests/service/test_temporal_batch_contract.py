"""Same-grid batch policy admission does not grant other LSTM compositions access."""

import copy

import pytest

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.recovery_capabilities import recovery_capabilities
from dsnnml.domain.temporal_incremental import validate_frozen_temporal_recipe
from dsnnml.service.candidate_parent import CandidateParentError, candidate_recipe
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from dsnnml.service.schemas import IncrementalCandidateSubmit
from tests.service.test_temporal_design_plan import recipe as derived_recipe
from tests.service.test_temporal_field_api import recipe


@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("interval", [None, 0, 1, 3])
def test_recipe_mapping_compile_and_recovery_declaration(derived, interval):
    parent = (derived_recipe if derived else recipe)()
    before = copy.deepcopy(parent)
    body = dict(epochs=2, batch_size=7, lr=.001, seed=42, reason="test", temporal_checkpoint_interval_batches=interval)
    child = candidate_recipe({"recipe_snapshot": parent}, "parent",
                             {"checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64}, body)
    assert parent == before
    graph = ModelGraph.from_dict(child)
    validate_frozen_temporal_recipe(ModelGraph.from_dict(parent), graph)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    node = next(n for n in recovery_capabilities(profile)["nodes"] if n["component"] == "LSTMBlackbox")
    assert node["granularities"] == (["completed_batch"] if interval else ["completed_epoch"])
    assert child["nodes"][1]["parameters"].get("checkpoint_interval_batches", 0) == (interval or 0)
    if interval:
        for device in ("auto", "cuda:0"):
            with pytest.raises(ComputeDeviceError):
                ensure_candidate_device(child, device)


@pytest.mark.parametrize("value", [True, -1, 1.5, "1"])
def test_schema_rejects_non_integer_interval(value):
    from pydantic import ValidationError
    with pytest.raises(ValidationError) as error:
        IncrementalCandidateSubmit(temporal_checkpoint_interval_batches=value)
    assert any(v["loc"] == ("temporal_checkpoint_interval_batches",) for v in error.value.errors())


@pytest.mark.parametrize("component", ["LSTMBlackbox", "CNNFieldEncoder", "TransformerEncoder",
                                       "GNNTopologyModel", "FieldSurrogate", "JointTemporalField"])
@pytest.mark.parametrize("interval", [0, 1])
def test_other_family_cannot_use_temporal_option_even_zero(component, interval):
    raw = recipe()
    node = raw["nodes"][1]
    node["component"] = component
    raw.update(nodes=[node], edges=[], output_node=node["node_id"], metadata={})
    # Structurally readable graph: rejection must not rely on missing graph fields.
    ModelGraph.from_dict(raw)
    before = copy.deepcopy(raw)
    with pytest.raises(CandidateParentError) as error:
        candidate_recipe({"recipe_snapshot": raw}, "parent", {}, {"temporal_checkpoint_interval_batches": interval})
    assert error.value.code == "CANDIDATE_CONFIGURATION_INVALID"
    assert raw == before
