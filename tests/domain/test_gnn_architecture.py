import pytest

from dsnnml.domain.gnn_architecture import gnn_architecture_plan, validate_gnn_definition


def draft(aggregator="sage"):
    return {"schema_version": "1.0", "component_id": "custom:gnn-small", "component_version": "1",
            "display_name": "小型环面GNN", "base_component": "GNNTopologyModel",
            "architecture": {"contract": "gnn-annulus-v1", "hidden_dim": 8, "n_layers": 1,
                             "dropout": 0, "aggregator": aggregator,
                             "n_heads": 2 if aggregator == "gat" else 1, "attn_leaky_slope": .2}}


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_parameter_count_and_snapshot_identity(aggregator):
    from dsnnml.models.gnn_designed import gnn_config_from_snapshot
    from dsnnml.models.gnn_topology import GNNTopologyModel

    raw = draft(aggregator)
    pinned = validate_gnn_definition(raw, require_digest=False)
    dims = dict(cond_dim=2, n_rings=3, n_sectors=4, n_vars=1, pod_modes=3)
    plan = gnn_architecture_plan(pinned, **dims)
    config = dict(dims, **{k: v for k, v in pinned["architecture"].items() if k != "contract"}, component_definition=pinned)
    model = GNNTopologyModel(gnn_config_from_snapshot(config))
    assert sum(p.numel() for p in model.parameters()) == plan["parameter_count"]
    assert vars(model.config)["component_definition"] == pinned
    raw["architecture"]["hidden_dim"] = 32
    assert pinned["architecture"]["hidden_dim"] == 8
    config["hidden_dim"] = 16
    with pytest.raises(ValueError, match="differs"):
        gnn_config_from_snapshot(config)


@pytest.mark.parametrize("key,value", [("hidden_dim", True), ("n_layers", 9), ("dropout", float("nan")),
    ("aggregator", []), ("n_heads", 2), ("attn_leaky_slope", 0), ("unknown", 1)])
def test_invalid_structure(key, value):
    raw = draft()
    raw["architecture"][key] = value
    with pytest.raises(ValueError):
        validate_gnn_definition(raw, require_digest=False)


def test_dimensions_budget_and_digest():
    raw = draft()
    pinned = validate_gnn_definition(raw, require_digest=False)
    with pytest.raises(ValueError):
        gnn_architecture_plan(pinned, cond_dim=2, n_rings=100, n_sectors=100, n_vars=1, pod_modes=3)
    pinned["component_version"] = "2"
    with pytest.raises(ValueError, match="sha256"):
        validate_gnn_definition(pinned)


def test_largest_allowed_sage_fits_parameter_budget():
    raw = draft()
    raw["architecture"].update(hidden_dim=512, n_layers=8)
    pinned = validate_gnn_definition(raw, require_digest=False)
    plan = gnn_architecture_plan(pinned, cond_dim=256, n_rings=32, n_sectors=32, n_vars=1, pod_modes=512)
    assert plan["parameter_count"] == 4_856_832


def test_same_shape_new_version_cannot_mix_candidate_recipe():
    from dsnnml.domain.gnn_incremental import validate_frozen_field_recipe
    from dsnnml.domain.model_graph import ModelGraph
    from tests.service.test_gnn_candidate_contract import recipe

    # Use an existing valid fixed topology without fitting or constructing a model.
    raw = recipe()
    node = next(n for n in raw["nodes"] if n["component"] == "GNNTopologyModel")
    node["parameters"]["component_definition"] = validate_gnn_definition(draft(), require_digest=False)
    parent = ModelGraph.from_dict(raw)
    changed = draft()
    changed["component_version"] = "2"
    node["parameters"]["component_definition"] = validate_gnn_definition(changed, require_digest=False)
    with pytest.raises(ValueError, match="preserve"):
        validate_frozen_field_recipe(parent, ModelGraph.from_dict(raw))
