"""Internal fixed-POD parent preparation; does not enable GNN candidate APIs."""

import copy
import re

from dsnnml.service.gnn_snapshot import validate_gnn_snapshot
from dsnnml.service.parent_snapshot import read_pinned_snapshot


def validate_gnn_parent(payload, configuration, expected_state, dataset_fingerprint):
    """Pure compatibility checks before installing any state; meta references work.

    This first candidate path excludes physics constraints. A valid inference
    snapshot with physics provenance is not permission for constrained fine-tuning.
    """
    if (not isinstance(dataset_fingerprint, dict)
            or set(dataset_fingerprint) != {"kind", "sha256", "training_sha256", "split_sha256"}
            or dataset_fingerprint.get("kind") != "graph-field-arrays-v1"
            or any(not isinstance(dataset_fingerprint.get(key), str)
                   or not re.fullmatch("[0-9a-f]{64}", dataset_fingerprint[key])
                   for key in ("sha256", "training_sha256", "split_sha256"))):
        raise ValueError("invalid GNN candidate dataset fingerprint")
    state = validate_gnn_snapshot(payload, configuration, expected_state,
                                  {"enabled": False, "equations": [], "lambda_pde": 0.0})
    identity = payload["dataset_fingerprint"]
    if (identity["sha256"] == dataset_fingerprint["sha256"]
            or identity["training_sha256"] == dataset_fingerprint["training_sha256"]):
        raise ValueError("GNN candidates require changed training arrays, not just splitting or holdout")
    return state


def load_gnn_parent(workspace, spec, model, dataset_fingerprint):
    """Install validated GNN weights and frozen POD, returning POD state and lineage.

    Caller must admit the actual pinned dataset, create a new Adam/scheduler and
    implement candidate training separately. This never fits POD or restores any
    optimizer, scheduler, RNG or training progress. Semantic failures precede model
    mutation; device-allocation failures are not a transactional memory guarantee.
    """
    from dsnnml.domain.incremental import validate_incremental
    from dsnnml.models.reduction import PODReducer, PODReducerConfig

    validate_incremental(spec, component="GNNTopologyModel")
    root = workspace.absolute()
    parent = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("incremental parent must be a different service-owned Run")
    payload = read_pinned_snapshot(parent, spec, "GNNTopologyModel")
    state = validate_gnn_parent(payload, vars(model.config), model.state_dict(), dataset_fingerprint)
    pod_payload = copy.deepcopy(payload["pod"])
    reducer = PODReducer(PODReducerConfig(**pod_payload["config"]))
    reducer.load_state_dict(pod_payload["state_dict"])
    lineage = {**copy.deepcopy(spec), "status": "candidate_pending_approval", "auto_publish": False,
               "pod_policy": "frozen_parent_basis_and_mean", "normalization": payload["normalization_policy"],
               "optimizer": "new_Adam", "scheduler": "new_CosineAnnealingLR",
               "parent_dataset_fingerprint": dict(payload["dataset_fingerprint"]),
               "candidate_dataset_fingerprint": dict(dataset_fingerprint),
               "catastrophic_forgetting_evaluated": False}
    model.load_state_dict(state)
    model.attach_pod(reducer)
    return pod_payload, lineage
