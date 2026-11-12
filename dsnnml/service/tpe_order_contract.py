"""Immutable-order binding shared by controlled TPE admission and execution."""

import copy
import hashlib
import json
import re

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.acceptance import normalize_acceptance_criteria, variable_units_from_bindings
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeRuntimeResources,
)
from dsnnml.training.tpe_replay import _validate

CONTRACT = "cnn-tpe-order-v1"
SEEDED_CONTRACT = "cnn-seeded-tpe-order-v1"
MULTI_CONTRACT = "cnn-multi-objective-tpe-order-v1"


def prepare_tpe_order(order, workspace, run_id):
    """Compile a trusted immutable order, never reserve it or create directories.

    The internal marker on a Run must be checked separately against the service
    repository. An order dictionary alone is not authority to execute or resume.
    """
    return _prepare_tpe_order(order, workspace, run_id, seeded=False)


def prepare_seeded_tpe_order(order, workspace, run_id):
    """Internal multi-seed compiler, not public admission or execution authority."""
    return _prepare_tpe_order(order, workspace, run_id, seeded=True)


def prepare_multi_tpe_order(order, workspace, run_id):
    """Compile the internal vector contract; not admission, dispatch or recovery authority."""
    return _prepare_tpe_order(order, workspace, run_id, seeded=False, multi=True)


def _prepare_tpe_order(order, workspace, run_id, *, seeded, multi=False):
    from dsnnml.service.cnn_execution import _parameters

    owned = copy.deepcopy(order)
    if (not isinstance(owned, dict) or not isinstance(owned.get("order_id"), str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", owned["order_id"])
            or owned.get("requested_delivery_format") != "onnx"
            or owned.get("device", "cpu") != "cpu"
            or owned.get("initialization_policy", "runtime_policy") not in {"runtime_policy", "fresh"}):
        raise ValueError("internal TPE order requires an identified ordinary CPU/ONNX order")
    graph = ModelGraph.from_dict(owned["recipe_snapshot"])
    if (len(graph.nodes) != 1 or graph.edges or graph.nodes[0].component != "CNNFieldEncoder"
            or graph.output_node != graph.nodes[0].node_id or graph.training_mode.value != "staged"):
        raise ValueError("TPE order requires one standalone staged CNN")
    node = graph.nodes[0]
    parameters = copy.deepcopy(node.parameters)
    hpo = parameters.pop("hpo", None)
    fields = {"sampler", "search_space", "max_trials", "timeout_seconds", "seed", "startup_trials",
              "max_suggestions", "max_reserved_epochs"}
    if seeded:
        fields.add("repetitions")
    if multi:
        fields.add("multi_objective")
    if (not isinstance(hpo, dict) or set(hpo) != fields or hpo["sampler"] != "tpe"
            or not isinstance(hpo["search_space"], dict)
            or set(hpo["search_space"]) - {"lr", "batch_size", "kernel_size", "component_definition"}):
        raise ValueError("unsupported internal TPE search configuration")
    finite = {key: hpo[key] for key in ("search_space", "max_trials", "timeout_seconds", "seed")}
    if seeded:
        finite["repetitions"] = hpo["repetitions"]
    if multi:
        finite["multi_objective"] = hpo["multi_objective"]
    # Reuse existing bounded choice validation, not its shuffled candidate order.
    plan_cnn_search({**parameters, "hpo": finite})
    space = copy.deepcopy(hpo["search_space"])
    version = "finite-tpe-replay-v1"
    if "component_definition" in space:
        from dsnnml.domain.cnn_architecture import validate_cnn_definition

        space["component_definition"] = [validate_cnn_definition(value) for value in space["component_definition"]]
        version = "finite-tpe-architecture-replay-v1"
    spec = {"version": version, "optuna_version": "4.5.0", "space": space,
            "seed": hpo["seed"], "startup_trials": hpo["startup_trials"],
            "max_trials": hpo["max_trials"], "max_suggestions": hpo["max_suggestions"]}
    if multi:
        spec.update(version="finite-tpe-multi-objective-replay-v1",
                    multi_objective=copy.deepcopy(hpo["multi_objective"]))
    _validate(spec, [])  # Pure validation: does not create an Optuna Study.
    limit = hpo["max_reserved_epochs"]
    count = spec["max_trials"] * (len(hpo["repetitions"]["training_seeds"]) if seeded else 1)
    if (type(limit) is not int or not 1 <= limit <= 256
            or parameters.get("epochs", 20) * count > limit):
        raise ValueError("TPE order epoch budget cannot cover its initial candidates")
    clean = copy.deepcopy(owned["recipe_snapshot"])
    clean["nodes"][0]["parameters"] = parameters
    clean_graph = ModelGraph.from_dict(clean)
    profile = GraphExecutionProfile.compile(clean_graph, ExecutionPlanner.build(clean_graph))
    bindings = owned.get("data_bindings")
    if not isinstance(bindings, dict) or set(bindings) != {node.node_id + ".training_data"}:
        raise ValueError("TPE order requires exactly its CNN training_data binding")
    normalize_acceptance_criteria(owned.get("acceptance_criteria", []),
                                  variable_units=variable_units_from_bindings(bindings))
    inputs = {"training_data": ArtifactRef.from_value(bindings[node.node_id + ".training_data"])}
    contract = MULTI_CONTRACT if multi else SEEDED_CONTRACT if seeded else CONTRACT
    fingerprint = hashlib.sha256(json.dumps({"contract": contract, "order": owned},
        sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    envelope = NodeExecutionEnvelope.from_plan(clean_graph, profile.plan, node.node_id,
                                               inputs=inputs, execution_fingerprint=fingerprint)
    context = NodeExecutionContext(component=node.component, node_id=node.node_id, stage_id=envelope.stage_id,
        inputs=inputs, envelope=envelope, execution_fingerprint=fingerprint,
        runtime=NodeRuntimeResources.from_local_workspace(run_id, workspace, device="cpu"))
    normalized = _parameters(context)
    # The envelope remains the compiled base graph; the internal executor performs
    # the same normalization and binds the TPE specification in its search digest.
    result = {"context": context, "spec": spec, "timeout_seconds": hpo["timeout_seconds"],
            "max_reserved_epochs": limit, "parameters": normalized, "order_fingerprint": fingerprint}
    if seeded:
        result.update(repetitions=copy.deepcopy(hpo["repetitions"]), internal_execution_contract=contract,
                      planned_evaluations=count, planned_epochs=count * normalized["epochs"])
    if multi:
        result.update(internal_execution_contract=contract, planned_evaluations=count,
                      planned_epochs=count * normalized["epochs"])
    return result
