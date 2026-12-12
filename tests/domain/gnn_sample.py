"""Pure GNN definition sample shared with installed CPU acceptance."""


def draft(aggregator="sage"):
    return {"schema_version": "1.0", "component_id": "custom:gnn-small", "component_version": "1",
            "display_name": "小型环面GNN", "base_component": "GNNTopologyModel",
            "architecture": {"contract": "gnn-annulus-v1", "hidden_dim": 8, "n_layers": 1,
                             "dropout": 0, "aggregator": aggregator,
                             "n_heads": 2 if aggregator == "gat" else 1, "attn_leaky_slope": .2}}
