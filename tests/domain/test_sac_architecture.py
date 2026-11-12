"""SAC design math only; model allocation checks never take optimizer steps."""

import copy
import json
from pathlib import Path

import onnx  # noqa: F401 -- Windows native import order
import pytest

from dsnnml.domain.sac_architecture import (
    sac_architecture_plan,
    sac_definition_schema,
    validate_sac_definition,
)


def draft():
    return dict(schema_version="1.0", component_id="custom:sac-small", component_version="1",
                display_name="小型SAC", base_component="SACAgent",
                architecture=dict(contract="sac-mlp-v1", actor_hidden_dims=[32, 32],
                                  critic_hidden_dims=[32, 32], activation="relu"))


@pytest.mark.parametrize("width,state,action", [(1, 1, 1), (8, 2, 1), (32, 2, 1), (64, 16, 16)])
def test_plan_matches_actual_fixed_actor_critic_and_policy(width, state, action):
    import torch

    from dsnnml.models.drl.sac import QCritic, SquashedGaussianActor
    from dsnnml.training.sac_offline import DeterministicSACPolicy

    raw = draft()
    raw["architecture"].update(actor_hidden_dims=[width, width], critic_hidden_dims=[width, width])
    definition = validate_sac_definition(raw, require_digest=False)
    plan = sac_architecture_plan(definition, state_dim=state, action_dim=action)
    with torch.random.fork_rng(devices=[]):
        actor = SquashedGaussianActor(state, action, width)
        critic = QCritic(state, action, width)
        policy = DeterministicSACPolicy(actor)
        def count(model):
            return sum(p.numel() for p in model.parameters())
        assert plan["actor_parameter_count"] == count(actor)
        assert plan["critic_parameter_count"] == count(critic)
        assert plan["policy_module_parameter_count"] == count(policy)
        assert plan["deterministic_path_parameter_count"] == count(actor.body) + count(actor.mean)
        assert plan["optimizer_parameter_count"] == count(actor) + 2 * count(critic) + 1
        assert plan["total_network_parameter_count"] == count(actor) + 4 * count(critic) + 1
        for row in plan["actor_layers"]:
            layer = dict(actor.named_modules())[row["module"][6:]]
            assert count(layer) == row["parameter_count"]
        for row in plan["critics"][0]["layers"]:
            assert count(dict(critic.named_modules())[row["module"][3:]]) == row["parameter_count"]
    assert plan["production_training_supported"] is True


def test_nonuniform_shapes_digest_and_no_mutation():
    raw = draft()
    raw["architecture"].update(actor_hidden_dims=[7], critic_hidden_dims=[9, 5, 3, 2])
    original = copy.deepcopy(raw)
    pinned = validate_sac_definition(raw, require_digest=False)
    plan = sac_architecture_plan(pinned, state_dim=2, action_dim=3)
    assert plan["actor_parameter_count"] == 21 + 2 * 24
    assert plan["critic_parameter_count"] == 54 + 50 + 18 + 8 + 3
    assert raw == original and "definition_sha256" not in raw
    assert validate_sac_definition(pinned) == pinned
    pinned["architecture"]["actor_hidden_dims"][0] = 8
    assert plan["definition"]["architecture"]["actor_hidden_dims"] == [7]
    with pytest.raises(ValueError, match="sha256"):
        validate_sac_definition(pinned)


@pytest.mark.parametrize("value", [[], [True], [1.0], ["8"], [0], [257], [8]*5, 8, None, [[8]], [float("nan")]])
@pytest.mark.parametrize("field", ["actor_hidden_dims", "critic_hidden_dims"])
def test_invalid_widths(field, value):
    raw = draft()
    raw["architecture"][field] = value
    with pytest.raises(ValueError):
        validate_sac_definition(raw, require_digest=False)


@pytest.mark.parametrize("field,value", [("activation", "gelu"), ("contract", "v0"), ("dropout", .1),
    ("gamma", .9), ("action_low", -2), ("state_dim", 2), ("hidden", 32)])
def test_unknown_or_training_fields_rejected(field, value):
    raw = draft()
    raw["architecture"][field] = value
    with pytest.raises(ValueError):
        validate_sac_definition(raw, require_digest=False)


@pytest.mark.parametrize("value", [True, 0, 17, 1.0, "2", None])
def test_dimensions_strict(value):
    definition = validate_sac_definition(draft(), require_digest=False)
    for field in ("state_dim", "action_dim"):
        with pytest.raises(ValueError):
            sac_architecture_plan(definition, **{**dict(state_dim=2, action_dim=1), field: value})


def test_digest_identity_unicode_and_required_fields():
    raw = draft()
    for key in tuple(raw):
        with pytest.raises(ValueError):
            validate_sac_definition({k: v for k, v in raw.items() if k != key}, require_digest=False)
    for change in ({"component_id": "../bad"}, {"component_version": ""}, {"display_name": " "},
                   {"display_name": "\ud800"}, {"definition_sha256": "0"*64}, {"unknown": True}):
        with pytest.raises(ValueError):
            validate_sac_definition({**raw, **change}, require_digest=False)
    with pytest.raises(ValueError):
        validate_sac_definition(raw)
    pinned = validate_sac_definition(raw, require_digest=False)
    other = validate_sac_definition({**raw, "component_version": "2"}, require_digest=False)
    assert pinned["definition_sha256"] != other["definition_sha256"]
    schema = sac_definition_schema()
    for field in list(schema["properties"].values()) + list(schema["properties"]["architecture"]["properties"].values()):
        assert field["description_zh"] == field["description"]


def test_shipped_example_and_largest_shape():
    path = Path(__file__).resolve().parents[2] / "contracts/examples/sac-component-definition.json"
    assert json.loads(path.read_text(encoding="utf-8")) == draft()
    raw = draft()
    raw["architecture"].update(actor_hidden_dims=[256]*4, critic_hidden_dims=[256]*4)
    plan = sac_architecture_plan(validate_sac_definition(raw, require_digest=False), state_dim=16, action_dim=16)
    assert plan["optimizer_parameter_count"] <= 1_000_000
    assert len(plan["actor_layers"]) == 6 and len(plan["critics"]) == 4
