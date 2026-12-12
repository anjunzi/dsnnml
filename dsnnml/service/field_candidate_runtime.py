"""Internal inherited preparation against owned immutable parent orders."""

import copy
import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.field_incremental import field_candidate_budget, field_execution_parameters
from dsnnml.domain.incremental import validate_incremental
from dsnnml.domain.initialization import execution_config_digest
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.field_candidate_data import open_field_candidate_data
from dsnnml.service.field_parent import read_field_parent_details
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.service.stage_manifest import stage_fingerprint
from dsnnml.training.field_candidate import field_parent_identity, validate_field_candidate_arrays


@dataclass(frozen=True)
class PreparedFieldCandidate:
    parent: object
    evidence: dict
    fit_report: dict
    arrays: dict
    dataset_fingerprint: dict
    budget: dict
    incremental: dict
    parent_identity: str
    root_fit: dict


def _frozen(recipe):
    value = copy.deepcopy(recipe)
    nodes = value.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != 1 or nodes[0].get("component") != "FieldSurrogate":
        raise ValueError("field candidate requires the fixed single-component recipe")
    for key in ("epochs", "batch_size", "lr", "seed", "incremental"):
        nodes[0]["parameters"].pop(key, None)
    return json.dumps(value, sort_keys=True, allow_nan=False)


def field_order_identity(order):
    """Bind the complete validated recipe and stable order ID, never a retry ID."""
    recipe = order["recipe_snapshot"]
    _frozen(recipe)
    graph = ModelGraph.from_dict(recipe)
    node = graph.nodes[0]
    candidate_id = None
    if "incremental" in node.parameters:
        validate_incremental(node.parameters["incremental"], component="FieldSurrogate")
        candidate_id = order.get("order_id")
        if (not isinstance(candidate_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id) is None
                or "hpo" in node.parameters or order.get("device", "cpu") != "cpu"):
            raise ValueError("field candidate producer requires a stable order ID and CPU device")
    parameters = field_execution_parameters(order.get("delivery_options", {}), candidate_id)
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    ref = ArtifactRef.from_value(order["data_bindings"][node.node_id + ".training_data"])
    fingerprint = stage_fingerprint(profile, "FieldSurrogate", node_id=node.node_id, inputs={"training_data": ref},
        execution_parameters=parameters, config_digest=execution_config_digest(profile, order))
    return graph, fingerprint, candidate_id


@contextmanager
def open_prepared_field_candidate(workspace, recipe, artifact, *, check=lambda point: None):
    """No training or files written; pins immediate parent and candidate data.

    CPU-only, ordinary or inherited owned producer. Assessment metadata is pinned
    here; its files must pass the shared role reader before any training starts.
    Public admission and job persistence remain separate.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    observed_paths = set()

    def guard(path):
        require_independent_path(path)
        observed_paths.add(path)

    def recheck():
        for path in observed_paths:
            require_independent_path(path)

    _frozen(recipe)
    parameters = recipe["nodes"][0]["parameters"]
    spec = copy.deepcopy(parameters.get("incremental"))
    validate_incremental(spec, component="FieldSurrogate")
    budget = field_candidate_budget(parameters)
    root = Path(workspace).absolute()
    parent_path = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent_path.resolve() != parent_path or root == parent_path:
        raise ValueError("field parent must be another owned Run")
    check("field_candidate_parent_order")
    order_path = parent_path / "order.json"
    order_bytes = _read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                             read_guard=guard)
    order = json.loads(order_bytes)
    if not isinstance(order, dict) or _frozen(order["recipe_snapshot"]) != _frozen(recipe):
        raise ValueError("field candidate must freeze complete parent recipe except budget/seed")
    graph, fingerprint, candidate_id = field_order_identity(order)
    pins = {key: spec[key] for key in ("parent_job_id", "checkpoint_sha256", "model_sha256")}
    details = read_field_parent_details(parent_path, pins, graph, execution_fingerprint=fingerprint,
        candidate_id=candidate_id, check=lambda: check("field_candidate_parent"), read_guard=guard)
    model, evidence = details.model, details.evidence
    location = _stage_snapshot_location(parent_path, "FieldSurrogate", "checkpoint", pins, read_guard=guard)
    with open_field_candidate_data(artifact, sequence_length=model.config.seq_len, stride=evidence["stride"],
            condition_variables=model.config.cond_variables, field_variables=model.config.field_variables,
            check=check, read_guard=guard) as (_, arrays, identity):
        observed = validate_field_candidate_arrays(model, evidence, arrays, budget["batch_size"], check=check)
        if observed != identity:
            raise ValueError("field candidate data identity changed")
        recheck()
        yield PreparedFieldCandidate(model, evidence, details.fit_report, arrays, identity, budget, spec,
                                     field_parent_identity(model, evidence), details.root_fit)
    check("field_candidate_parent_exit")
    if (_read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                   read_guard=guard) != order_bytes
            or _stage_snapshot_location(parent_path, "FieldSurrogate", "checkpoint", pins, read_guard=guard) != location):
        raise ValueError("field parent order/stage changed during use")
    # Recheck the actual files and status, not just unchanged JSON declarations.
    read_field_parent_details(parent_path, pins, graph, execution_fingerprint=fingerprint,
        candidate_id=candidate_id, check=lambda: check("field_candidate_parent_exit"), read_guard=guard)
    recheck()
