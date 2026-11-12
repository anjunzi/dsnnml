"""Internal frozen Joint candidate contracts; not a production admission gate."""

import copy
import json

from dsnnml.domain.execution import ExecutionShape, GraphExecutionProfile
from dsnnml.domain.incremental import validate_incremental
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.temporal_incremental import validate_temporal_assessment

_BUDGET = {"epochs": 4, "batch_size": 8, "lr": .001, "seed": 42}


def _profile(raw, *, candidate=False):
    if (not isinstance(raw, dict) or set(raw) - {"schema_version", "graph_id", "name", "training_mode",
            "nodes", "edges", "output_node", "metadata"}
            or not isinstance(raw.get("nodes"), list) or len(raw["nodes"]) != 1):
        raise ValueError("joint parent/candidate requires one exact graph")
    clean = copy.deepcopy(raw)
    node = clean["nodes"][0]
    if (not isinstance(node, dict) or set(node) - {"node_id", "component", "kind", "trainable",
            "parameters", "input_ports", "output_ports", "metadata"}
            or node.get("trainable") is not True or not isinstance(node.get("parameters"), dict)):
        raise ValueError("joint parent/candidate node is not an explicit trainable model")
    spec = node["parameters"].pop("incremental", None) if candidate else None
    if candidate:
        required = {"parent_job_id", "checkpoint_sha256", "model_sha256", "reason"}
        if not isinstance(spec, dict) or not required <= set(spec) or set(spec) - required - {"assessment"}:
            raise ValueError("joint candidate requires four pinned identity fields and optional assessment")
        validate_incremental({key: spec[key] for key in required}, component="JointTemporalField")
        if "assessment" in spec:
            validate_temporal_assessment(spec["assessment"], node["parameters"])
    graph = ModelGraph.from_dict(clean)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    if profile.shape is not ExecutionShape.JOINT_TEMPORAL:
        raise ValueError("joint candidate requires the fixed JointTemporalField recipe")
    return profile, spec


def joint_parent_profile(raw):
    """Parse either parent recipe strictly, without granting Run eligibility."""
    nodes = raw.get("nodes") if isinstance(raw, dict) else None
    parameters = nodes[0].get("parameters") if isinstance(nodes, list) and len(nodes) == 1 and isinstance(nodes[0], dict) else None
    return _profile(raw, candidate=isinstance(parameters, dict) and "incremental" in parameters)


def validate_frozen_joint_recipe(parent, candidate):
    """Return parent profile, validated new budget and pinned parent identity.

    Only epoch/batch/lr/seed may change. Incremental is understood here solely
    for internal preparation; the public graph compiler continues to reject it.
    Optional assessment pins diagnostics only. Service ownership is checked separately.
    """
    profile, _ = joint_parent_profile(parent)
    target, spec = _profile(candidate, candidate=True)

    def frozen(value):
        snapshot = value.graph.to_dict()
        parameters = snapshot["nodes"][0]["parameters"]
        for key in _BUDGET:
            parameters.pop(key, None)
        parameters.pop("checkpoint_interval_batches", None)
        return json.dumps(snapshot, sort_keys=True, allow_nan=False)

    if frozen(profile) != frozen(target):
        raise ValueError("joint candidate must freeze the complete parent recipe except budget and seed")
    params = target.graph.nodes[0].parameters
    budget = {key: params.get(key, default) for key, default in _BUDGET.items()}
    if "checkpoint_interval_batches" in params:
        budget["checkpoint_interval_batches"] = params["checkpoint_interval_batches"]
    return profile, budget, spec
