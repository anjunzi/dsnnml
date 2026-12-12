"""Validated parent-state preparation for independent LSTM candidate training."""

import re
from types import SimpleNamespace

from dsnnml.service.lstm_snapshot import model_configuration, validate_lstm_snapshot
from dsnnml.service.parent_snapshot import read_pinned_snapshot


def validate_lstm_parent(payload, configuration, preprocessing, expected_state, dataset_fingerprint):
    """Validate all inherited state before installation; no RNG or model mutation."""
    if configuration.get("attention_enabled") is not False or type(preprocessing.get("pinn_enabled")) is not bool:
        raise ValueError("LSTM candidates require disabled attention and explicit physics status")
    if preprocessing["pinn_enabled"]:
        from dsnnml.training.constraint_registry import build_candidate_blackbox_constraints

        if "component_definition" in configuration:
            from dsnnml.domain.lstm_architecture import lstm_definition_for_parameters

            pinned = lstm_definition_for_parameters({key: configuration[key] for key in (
                "component_definition", "input_variables", "output_variables")})
            if (configuration.get("hidden_dims") != pinned["architecture"]["hidden_dims"]
                    or configuration.get("dropout") != pinned["architecture"]["dropout"]):
                raise ValueError("custom LSTM physics structure differs from its definition")
        build_candidate_blackbox_constraints(
            SimpleNamespace(enabled=True, equations=preprocessing.get("pinn_equations"),
                            lambda_pde=preprocessing.get("pinn_lambda")),
            input_variables=configuration["input_variables"], output_variables=configuration["output_variables"],
        )
    if (not isinstance(dataset_fingerprint, dict)
            or set(dataset_fingerprint) != {"kind", "sha256"}
            or dataset_fingerprint.get("kind") != "lstm-window-tensors-v1"
            or not isinstance(dataset_fingerprint.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", dataset_fingerprint["sha256"])):
        raise ValueError("invalid candidate window dataset fingerprint")
    state = validate_lstm_snapshot(payload, configuration, preprocessing, expected_state)
    if payload["dataset_fingerprint"]["sha256"] == dataset_fingerprint["sha256"]:
        raise ValueError("LSTM candidates require changed window data")
    return state


def load_lstm_parent(workspace, spec, model, preprocessing, dataset_fingerprint):
    """Install a sibling Run's pinned weights and normalization after full checks.

    New optimizer construction remains Trainer's responsibility. This function
    neither restores progress nor modifies the parent files or payload tensors.
    """
    from dsnnml.domain.incremental import validate_incremental
    from dsnnml.inference.storage_scope import require_independent_path

    validate_incremental(spec, component="LSTMBlackbox")
    root = workspace.absolute()
    parent = root.parent / spec["parent_job_id"]
    if root.resolve() != root or parent.resolve() != parent or parent == root or parent.parent != root.parent:
        raise ValueError("incremental parent must be a different service-owned Run")
    recipe_paths = ()
    if preprocessing.get("pinn_enabled"):
        import json

        from dsnnml.domain.lstm_incremental import validate_frozen_lstm_recipe
        from dsnnml.domain.model_graph import ModelGraph
        from dsnnml.service.candidate_parent import _read_file

        recipe_paths = (parent / "order.json", root / "order.json")
        graphs = [ModelGraph.from_dict(json.loads(_read_file(
            path, 8 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
            read_guard=require_independent_path,
        ))["recipe_snapshot"]) for path in recipe_paths]
        validate_frozen_lstm_recipe(*graphs)
    payload = read_pinned_snapshot(parent, spec, "LSTMBlackbox")
    state = validate_lstm_parent(payload, model_configuration(model), preprocessing,
                                 model.state_dict(), dataset_fingerprint)
    for path in recipe_paths:
        require_independent_path(path)
    model.load_state_dict(state)
    return {**spec, "status": "candidate_pending_approval", "auto_publish": False,
            "parent_dataset_fingerprint": dict(payload["dataset_fingerprint"]),
            "candidate_dataset_fingerprint": dict(dataset_fingerprint),
            "normalization": "frozen_parent_training_statistics", "optimizer": "new_AdamW",
            "catastrophic_forgetting_evaluated": False}
