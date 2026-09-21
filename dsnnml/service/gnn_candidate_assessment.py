"""Internal full-field ONNX comparison on fixed annulus holdout samples."""

import hashlib
import math

from dsnnml.domain.candidate_assessment import validate_assessment
from dsnnml.service.gnn_candidate_data import MAX_GRAPH_NODES, open_gnn_candidate_data
from dsnnml.service.gnn_snapshot import validate_gnn_pod

MAX_BATCH_ELEMENTS = 262144


def compare_gnn_models(parent_model, candidate_model, spec, parameters, *, parent_pod,
                       physics_contract=None, check=lambda point: None):
    """Compare fixed ONNX bytes; caller obtains POD from the pinned parent snapshot.

    Only holdout contributes to metrics. POD projection measures representation
    residual, not candidate model selection or a per-variable theoretical bound.
    No confidence, source-independence or production approval is inferred.
    Optional physics evidence comes from the same authenticated parent as POD;
    residual reduction is descriptive and does not imply accuracy improvement.
    """
    import numpy as np
    import onnxruntime as ort

    from dsnnml.training.streaming_regression import RegressionAccumulator

    validate_assessment(spec, parameters, "GNNTopologyModel")
    if any(type(parameters.get(key)) is not int or parameters[key] < 1 for key in ("n_rings", "n_sectors", "n_vars")):
        raise ValueError("GNN assessment requires resolved topology")
    nodes = parameters["n_rings"] * parameters["n_sectors"]
    if nodes > MAX_GRAPH_NODES:
        raise ValueError("GNN assessment topology exceeds node budget")
    physics = None
    if physics_contract is not None:
        from dsnnml.training.fixed_field_physics import FixedFieldPhysics

        physics = FixedFieldPhysics.from_manifest(
            physics_contract, **{key: parameters[key] for key in ("n_rings", "n_sectors", "n_vars")})
    variables = parameters["field_variables"]
    input_width, field_width = len(parameters["condition_variables"]), nodes * parameters["n_vars"]
    if not isinstance(parent_pod, dict) or not isinstance(parent_pod.get("config"), dict):
        raise ValueError("GNN assessment requires a frozen parent POD")
    pod_config = {"field_dim": field_width, "n_modes": parent_pod["config"].get("n_modes"), "field_variables": variables}
    pod_state = validate_gnn_pod(parent_pod, pod_config, check=lambda: check("gnn_assessment_pod"))
    # Float64 projection avoids avoidable float32 cancellation in a diagnostic.
    mean, basis = (pod_state[key].numpy().astype(np.float64) for key in ("field_mean", "basis"))
    models = (parent_model, candidate_model)
    if any(not isinstance(model, bytes) or not model or len(model) > 128 * 1024 * 1024 for model in models):
        raise ValueError("GNN assessment requires bounded ONNX bytes")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    check("gnn_assessment_models")
    sessions = [ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"]) for model in models]
    for session in sessions:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1
                or inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)"
                or len(inputs[0].shape) != 2 or len(outputs[0].shape) != 2
                or inputs[0].shape[1] != input_width or outputs[0].shape[1] != field_width
                or not isinstance(inputs[0].shape[0], str) or not isinstance(outputs[0].shape[0], str)):
            raise ValueError("GNN assessment requires stateless dynamic-batch condition-to-full-field ONNX")
    report = {"schema_version": "1.0", "status": "review_required", "runtime": "onnxruntime_cpu",
              "scope": "fixed_holdout_full_field_empirical_comparison", "observation_unit": "field_sample",
              "metric_aggregation": "equal_weight_samples_and_nodes_per_field_variable",
              "relative_l2_reference": "uncentered_target_global_l2",
              "projection_policy": "fixed_parent_pod_no_refit_float64",
              "model_sha256": dict(zip(("parent", "candidate"), (hashlib.sha256(model).hexdigest() for model in models))),
              "used_for_training_or_selection": False, "source_independence_verified": False,
              "production_approved": False, "auto_publish": False, "datasets": {}}
    if physics is not None:
        report.update(schema_version="1.1", physics_contract=physics.manifest,
                      physics_interpretation="descriptive_regularization_residuals_not_pde_or_engineering_certification")
    for role, value in spec.items():
        accumulators = [RegressionAccumulator(variables) for _ in range(3)]
        physics_totals = {name: {} for name in ("parent", "candidate", "target")}

        def accumulate_physics(name, fields):
            if physics is not None:
                import torch

                check("gnn_assessment_physics")
                with torch.no_grad():
                    values = physics.loss(torch.from_numpy(fields))
                for key, residual in values.residuals.items():
                    physics_totals[name][key] = physics_totals[name].get(key, 0.) + float(residual) * len(fields)
        with open_gnn_candidate_data(value, parameters, check=check) as (ref, data, fingerprint):
            batch_size = max(1, min(64, MAX_BATCH_ELEMENTS // max(input_width, field_width)))
            for start in range(0, len(data.holdout), batch_size):
                check("gnn_assessment_batch")
                indices = data.holdout[start:start + batch_size]
                conditions, target = data.conditions[indices], data.fields[indices]
                flat_target = target.reshape(-1, len(variables))
                accumulate_physics("target", target)
                for name, session, accumulator in zip(("parent", "candidate"), sessions, accumulators):
                    check("gnn_assessment_model")
                    predictions = session.run(None, {session.get_inputs()[0].name: conditions})[0]
                    if (predictions.dtype != np.float32 or predictions.shape != target.shape
                            or not np.isfinite(predictions).all()):
                        raise ValueError("GNN assessment requires finite complete field predictions")
                    accumulator.update(predictions.reshape(-1, len(variables)), flat_target)
                    accumulate_physics(name, predictions)
                check("gnn_assessment_projection")
                projected = ((target.astype(np.float64) - mean) @ basis) @ basis.T + mean
                accumulators[2].update(projected.reshape(-1, len(variables)), flat_target)
            results = [accumulator.finalize() for accumulator in accumulators]
            scores = [result[0].per_variable for result in results]
            differences = {}
            for name in variables:
                parent, candidate = scores[0][name]["rmse"], scores[1][name]["rmse"]
                delta = candidate - parent
                relative = delta / parent if parent > 0 else None
                if relative is not None and not math.isfinite(relative):
                    relative = None
                differences[name] = {"parent_rmse": parent, "candidate_rmse": candidate,
                                     "rmse_increase": delta, "rmse_gain": -delta, "relative_rmse_increase": relative,
                                     "observed_regression": delta > 0, "statistical_significance_assessed": False}
            details = {"artifact": ref.to_dict(), "split": "holdout", "sample_count": len(data.holdout),
                       "node_count": nodes, "metric_row_count": len(data.holdout) * nodes,
                       "dataset_fingerprint": fingerprint,
                       "split_parameters": {key: parameters[key] for key in ("train_ratio", "val_ratio", "test_ratio", "split_seed")},
                       "parent_metrics": scores[0], "candidate_metrics": scores[1], "parent_pod_projection_metrics": scores[2],
                       "relative_l2": dict(zip(("parent", "candidate", "parent_pod_projection"), (result[1] for result in results))),
                       "comparison": differences}
            if physics is not None:
                residuals = {name: {key: total / len(data.holdout) for key, total in totals.items()}
                             for name, totals in physics_totals.items()}
                if any(not math.isfinite(value) for values in residuals.values() for value in values.values()):
                    raise ValueError("nonfinite GNN assessment physics residual")
                details["physics_diagnostics"] = {
                    "aggregation": "equal_weight_holdout_samples", "residuals": residuals,
                    "candidate_minus_parent": {key: residuals["candidate"][key] - value
                                               for key, value in residuals["parent"].items()},
                    "used_for_training_or_selection": False, "engineering_acceptance_assessed": False,
                }
        report["datasets"][role] = details
    check("gnn_assessment_complete")
    return report
