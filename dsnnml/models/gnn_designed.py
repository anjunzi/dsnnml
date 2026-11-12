"""Bind a controlled identity to the existing GNN without changing preset configs."""

import copy

from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, gnn_architecture_plan
from dsnnml.models.gnn_topology import GNNTopologyConfig


def bind_gnn_definition(config, definition):
    pinned = gnn_architecture_plan(definition, **{name: getattr(config, name) for name in
        ("cond_dim", "n_rings", "n_sectors", "n_vars", "pod_modes")})["definition"]
    if any(getattr(config, key) != pinned["architecture"][key] for key in STRUCTURAL_FIELDS):
        raise ValueError("GNN resolved structure differs from fixed definition")
    config.component_definition = pinned
    return config


def gnn_config_from_snapshot(raw):
    values = copy.deepcopy(raw)
    definition = values.pop("component_definition", None)
    config = GNNTopologyConfig(**values)
    return bind_gnn_definition(config, definition) if "component_definition" in raw else config
