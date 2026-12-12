"""Read-only frozen-recipe preparation for same-grid candidate workers/previews."""

import copy
import json
from contextlib import contextmanager
from dataclasses import dataclass

from dsnnml.domain.model_graph import ModelGraph
from dsnnml.domain.temporal_incremental import (
    resolved_temporal_candidate_parameters,
    validate_frozen_temporal_recipe,
)
from dsnnml.service.candidate_parent import _read_file
from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
from dsnnml.service.temporal_parent import read_temporal_parent
from dsnnml.training.temporal_candidate import validate_temporal_candidate_data
from dsnnml.training.temporal_candidate_resume import parent_identity


@dataclass(frozen=True)
class PreparedTemporalCandidate:
    budget: dict
    incremental: dict
    data: object
    parent: object
    parent_evidence: dict
    dataset_fingerprint: dict
    lineage: dict


@contextmanager
def open_prepared_temporal_candidate(workspace, recipe, artifact, *, check=lambda point: None):
    """Require another successful owned Run and frozen recipe before yielding.

    Restores a bounded CPU inference model; no training, GPU copy, files or global
    RNG mutations. A timed preview process is still required at the public seam.
    """
    from dsnnml.inference.storage_scope import require_independent_path

    observed = set()

    def guard(path):
        require_independent_path(path)
        observed.add(path)

    def recheck():
        for path in observed:
            require_independent_path(path)

    graph = ModelGraph.from_dict(recipe)
    budget, spec = resolved_temporal_candidate_parameters(graph)
    root = workspace.absolute()
    parent_path = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent_path.resolve() != parent_path or root == parent_path:
        raise ValueError("temporal candidate parent must be a different owned Run")
    check("temporal_candidate_parent_order")
    order_path = parent_path / "order.json"
    order = json.loads(_read_file(order_path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                                 read_guard=guard))
    if not isinstance(order, dict) or not isinstance(order.get("recipe_snapshot"), dict):
        raise ValueError("temporal parent requires a saved recipe")
    parent_graph = ModelGraph.from_dict(order["recipe_snapshot"])
    validate_frozen_temporal_recipe(parent_graph, graph)
    parent, evidence = read_temporal_parent(parent_path, spec, parent_graph,
                                            check=lambda: check("temporal_candidate_parent_snapshot"), read_guard=guard)
    with open_temporal_candidate_data(artifact, graph.metadata["temporal_data"],
                                      check=check, read_guard=guard) as (_, data, fingerprint):
        actual = validate_temporal_candidate_data(parent, evidence, data, budget["batch_size"], check=check)
        if actual != fingerprint:
            raise ValueError("temporal candidate data changed during preparation")
        lineage = {**copy.deepcopy(spec), "parent_identity": parent_identity(parent, evidence),
                   "parent_dataset_fingerprint": copy.deepcopy(evidence["dataset_fingerprint"]),
                   "candidate_dataset_fingerprint": copy.deepcopy(fingerprint),
                   "pod_policy": "frozen_parent_basis_and_mean",
                   "normalization_policy": "frozen_parent_pod_coefficient_normalization", "auto_publish": False}
        recheck()
        yield PreparedTemporalCandidate(budget, spec, data, parent, evidence, fingerprint, lineage)
        recheck()
