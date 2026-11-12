"""Internal read-only preparation shared by future fixed-field stage adapters."""

import copy
import json
import re
from contextlib import contextmanager

from dsnnml.domain.gnn_incremental import (
    field_candidate_nodes,
    field_candidate_physics,
    validate_frozen_field_recipe,
)
from dsnnml.domain.incremental import validate_incremental
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.pod_identity import resolve_field_pod_parameters, validate_pod_identity
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.gnn_candidate_data import MAX_GRAPH_NODES, open_gnn_candidate_data
from dsnnml.service.gnn_incremental import validate_gnn_parent
from dsnnml.service.parent_snapshot import read_pinned_snapshot


def resolved_candidate_parameters(graph):
    """Use the ordinary field defaults, with explicit candidate-only budgets."""
    from dsnnml.service.gnn_execution import (
        _finite_float,
        _nonnegative_int,
        _positive_int,
        _string_list,
    )

    _, network, _ = field_candidate_nodes(graph)
    from dsnnml.domain.gnn_architecture import resolve_gnn_parameters

    supplied = resolve_gnn_parameters(network.parameters)
    parameters = dict(supplied)
    for key in ("condition_variables", "field_variables"):
        parameters[key] = _string_list(supplied, key)
    for key, default in (("n_rings", 8), ("n_sectors", 24), ("n_vars", len(parameters["field_variables"])),
                         ("hidden_dim", 64), ("n_layers", 3), ("n_heads", 8), ("epochs", 2),
                         ("batch_size", 16), ("early_stopping_patience", 40)):
        parameters[key] = _positive_int(supplied, key, default)
    parameters["seed"] = _nonnegative_int(supplied, "seed", 42)
    parameters["checkpoint_interval_batches"] = _nonnegative_int(supplied, "checkpoint_interval_batches", 0)
    parameters["split_seed"] = _nonnegative_int(supplied, "split_seed", 42)
    for key, default in (("lr", .0001), ("attn_leaky_slope", .2), ("train_ratio", .7), ("val_ratio", .15), ("test_ratio", .15)):
        parameters[key] = _finite_float(supplied, key, default, minimum=0., minimum_inclusive=False)
    parameters["dropout"] = _finite_float(supplied, "dropout", .1, minimum=0., maximum=1.)
    parameters["aggregator"] = supplied.get("aggregator", "sage")
    if (parameters["epochs"] > 256 or parameters["batch_size"] > 1024 or parameters["lr"] > 1
            or parameters["seed"] >= 2**32 or parameters["early_stopping_patience"] > 256
            or parameters["n_rings"] * parameters["n_sectors"] > MAX_GRAPH_NODES
            or parameters["hidden_dim"] > 2048 or parameters["n_layers"] > 32 or parameters["n_heads"] > 256
            or parameters["dropout"] >= 1 or parameters["n_vars"] != len(parameters["field_variables"])
            or parameters["aggregator"] not in {"sage", "gat"}
            or (parameters["aggregator"] == "gat" and parameters["hidden_dim"] % parameters["n_heads"])):
        raise ValueError("GNN candidate structure or training budget is unsupported")
    validate_incremental(parameters.get("incremental"), parameters, "GNNTopologyModel")
    return parameters


@contextmanager
def open_prepared_gnn_candidate(workspace, recipe, artifact, *, check=lambda point: None):
    """Yield (resolved parameters, read-only data, validated parent payload, identity).

    No model weight allocation, fitting, file writes or RNG mutation. The recipe
    must remain an independent snapshot of the parent recipe, except new budgets.
    This is not public admission or an OS sandbox; timed preflight is still needed.
    """
    import torch

    from dsnnml.models.gnn_topology import GNNTopologyConfig, GNNTopologyModel
    from dsnnml.training.gnn_candidate import validate_candidate_batch_budget

    graph = ModelGraph.from_dict(recipe)
    parameters = resolved_candidate_parameters(graph)
    spec = parameters["incremental"]
    root = workspace.absolute()
    parent = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent.resolve() != parent or parent == root:
        raise ValueError("GNN candidate parent must be a different owned Run")
    check("gnn_candidate_parent_order")
    order = json.loads(_read_file(parent / "order.json", 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING"))
    if not isinstance(order, dict) or not isinstance(order.get("recipe_snapshot"), dict):
        raise ValueError("GNN parent lacks a valid saved recipe")
    validate_frozen_field_recipe(ModelGraph.from_dict(order["recipe_snapshot"]), graph)
    check("gnn_candidate_parent_snapshot")
    payload = read_pinned_snapshot(parent, spec, "GNNTopologyModel")
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("GNN parent native configuration is missing")
    modes = payload["config"].get("pod_modes")
    if type(modes) is not int or modes < 1:
        raise ValueError("GNN parent POD modes are invalid")
    pod, _, _ = field_candidate_nodes(graph)
    pod_parameters = resolve_field_pod_parameters(pod.parameters)
    requested_modes = pod_parameters.get("n_modes")
    if requested_modes is not None and (type(requested_modes) is not int or requested_modes != modes):
        raise ValueError("GNN parent POD modes do not match its saved recipe")
    dimension = parameters["n_rings"] * parameters["n_sectors"] * parameters["n_vars"]
    if modes > dimension:
        raise ValueError("GNN parent POD modes exceed field dimension")
    configuration = GNNTopologyConfig(
        **{key: parameters[key] for key in ("n_rings", "n_sectors", "n_vars", "hidden_dim", "n_layers", "n_heads",
                                          "dropout", "aggregator", "attn_leaky_slope")},
        cond_dim=len(parameters["condition_variables"]), pod_modes=modes, field_dim=dimension,
        input_variables=parameters["condition_variables"], output_variables=parameters["field_variables"],
    )
    if "component_definition" in parameters:
        from dsnnml.models.gnn_designed import bind_gnn_definition

        bind_gnn_definition(configuration, parameters["component_definition"])
    with open_gnn_candidate_data(artifact, parameters, check=check) as (_, data, identity):
        validate_candidate_batch_budget(parameters["n_rings"] * parameters["n_sectors"], parameters["hidden_dim"],
                                         parameters["n_layers"], parameters["batch_size"],
                                         (len(data.train), len(data.validation), len(data.holdout)))
        check("gnn_candidate_parent_semantics")
        with torch.device("meta"):
            model = GNNTopologyModel(configuration)
        pod_node, _, _ = field_candidate_nodes(graph)
        validate_pod_identity(payload.get("pod"), expected_definition=pod_node.parameters.get("component_definition"))
        validate_gnn_parent(payload, vars(configuration), model.state_dict(), identity,
                            physics=field_candidate_physics(graph),
                            check=lambda: check("gnn_candidate_parent_tensor"))
        yield parameters, data, payload, identity


def prepare_candidate_field_state(context, profile):
    """Prepare adapter metadata without ordinary full-training GPU tensor copies."""
    from dsnnml.training.config import PINNTrainConfig
    from dsnnml.training.constraint_registry import build_field_constraints

    pod, network, _ = field_candidate_nodes(profile.graph)
    physics = field_candidate_physics(profile.graph)
    order = context.extra.get("production_order") or {}
    candidate_id = order.get("order_id")
    if not isinstance(candidate_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id):
        raise ValueError("GNN candidate requires its immutable production order id")
    if order.get("requested_delivery_format", "onnx") != "onnx":
        raise ValueError("GNN candidates currently require ONNX delivery")
    bindings = context.extra["artifact_bindings"]
    source = bindings.for_node(pod.node_id)["snapshots"]
    conditions = bindings.for_node(network.node_id)["conditions"]
    if source.to_dict() != conditions.to_dict():
        raise ValueError("GNN candidate external ports must bind the same immutable dataset")
    recipe = copy.deepcopy(profile.graph.to_dict())
    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)
    with open_prepared_gnn_candidate(context.job_dir, recipe, source.to_dict(), check=check) as (parameters, data, parent, _):
        return {
            "job_context": context, "node_results": [], "dependency_artifacts": {},
            "gnn_candidate": {"candidate_id": candidate_id, "recipe": recipe},
            "cond_vars": parameters["condition_variables"], "field_vars": parameters["field_variables"],
            "n_rings": parameters["n_rings"], "n_sectors": parameters["n_sectors"],
            "gnn_parameters": {key: parameters[key] for key in ("n_vars", "hidden_dim", "n_layers", "dropout", "aggregator",
                                                               "n_heads", "attn_leaky_slope")},
            "pod_n_modes": parent["pod"]["config"]["n_modes"],
            "pod_energy_threshold": resolve_field_pod_parameters(pod.parameters).get("energy_threshold", .99),
            **({"pod_component_definition": copy.deepcopy(parent["pod"]["component_definition"])}
               if "component_definition" in parent["pod"] else {}),
            "epochs": parameters["epochs"], "lr": parameters["lr"], "patience": parameters["early_stopping_patience"],
            "job_id": context.job_id, "subject_id": profile.graph.graph_id, "subject_name": profile.graph.name,
            "architecture": "GNNTopologyModel", "fmu_step_ms": 1.,
            "constraint_bundle": build_field_constraints(PINNTrainConfig(**physics) if physics is not None else None,
                                                         n_rings=parameters["n_rings"], n_sectors=parameters["n_sectors"],
                                                         device=context.device),
            "split": {"train": len(data.train), "validation": len(data.validation), "holdout": len(data.holdout),
                      "seed": parameters["split_seed"]},
        }
