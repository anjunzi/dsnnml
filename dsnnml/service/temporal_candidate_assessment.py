"""Paired, observed-history next-field ONNX diagnostics on fixed test windows."""

import hashlib
import math

from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
from dsnnml.training.temporal_field_training import evaluate_temporal_field

MAX_BATCH_ELEMENTS = 262144


def compare_temporal_models(parent_model, candidate_model, spec, parameters, *, parent_fit,
                            check=lambda point: None):
    """Compare authenticated ONNX bytes using the same frozen parent's POD.

    Caller pins model origin and parent fit; arbitrary external ONNX uploads are
    not admitted by this helper. No fit/selection/recursive rollout is performed.
    Each target is counted once, even when observed input histories overlap.
    """
    import numpy as np
    import onnxruntime as ort

    from dsnnml.inference.storage_scope import require_independent_path

    observed = set()

    def guard(path):
        require_independent_path(path)
        observed.add(path)

    if not isinstance(spec, dict) or set(spec) != {"retention_data", "adaptation_data"}:
        raise ValueError("temporal assessment requires retention_data and adaptation_data")
    if (not isinstance(parameters, dict) or parameters.get("point_ids") != list(parent_fit.point_ids)
            or parameters.get("field_variables") != list(parent_fit.field_variables)
            or parameters.get("sequence_length") != parent_fit.model.sequence_length):
        raise ValueError("temporal assessment axes/window differ from frozen parent")
    width = parent_fit.model.sequence_length * parent_fit.model.field_dim
    if width > MAX_BATCH_ELEMENTS:
        raise ValueError("temporal assessment history exceeds batch element budget")
    models = (parent_model, candidate_model)
    if any(not isinstance(model, bytes) or not model or len(model) > 128 * 1024 * 1024 for model in models):
        raise ValueError("temporal assessment requires bounded ONNX bytes")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    check("temporal_assessment_models")
    sessions = [ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"]) for model in models]
    for session in sessions:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].name != "history" or outputs[0].name != "next_field"
                or inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)"
                or len(inputs[0].shape) != 2 or len(outputs[0].shape) != 2
                or inputs[0].shape[1] != width or outputs[0].shape[1] != parent_fit.model.field_dim
                or not isinstance(inputs[0].shape[0], str) or not isinstance(outputs[0].shape[0], str)):
            raise ValueError("temporal assessment requires stateless dynamic-batch history-to-next-field ONNX")
    report = {"schema_version": "1.0", "status": "review_required", "runtime": "onnxruntime_cpu",
              "scope": "fixed_test_observed_history_next_field_comparison", "observation_unit": "next_field_target",
              "evaluation_mode": "observed_history_one_step", "recursive_rollout_assessed": False,
              "projection_policy": "fixed_parent_pod_no_refit_float32", "basis_identity": parent_fit.basis_identity,
              "model_sha256": dict(zip(("parent", "candidate"), (hashlib.sha256(model).hexdigest() for model in models))),
              "used_for_training_or_selection": False, "source_independence_verified": False,
              "production_approved": False, "auto_publish": False, "datasets": {}}
    batch = min(64, MAX_BATCH_ELEMENTS // width)
    for role in ("retention_data", "adaptation_data"):
        with open_temporal_candidate_data(spec[role], parameters, check=check, read_guard=guard) as (ref, data, fingerprint):
            results = []
            for session in sessions:
                def predict(x):
                    check("temporal_assessment_prediction")
                    values = session.run(None, {"history": x.detach().cpu().numpy()})[0]
                    if (values.dtype != np.float32 or values.shape != (len(x), parent_fit.model.field_dim)
                            or not np.isfinite(values).all()):
                        raise ValueError("temporal assessment requires finite next-field predictions")
                    return values

                results.append(evaluate_temporal_field(parent_fit, data, batch_size=batch, check=check, predict=predict))
            comparison = {}
            for name in parent_fit.field_variables:
                parent, candidate = (result["per_variable"][name]["rmse"] for result in results)
                delta = candidate - parent
                relative = delta / parent if parent > 0 else None
                comparison[name] = {"parent_rmse": parent, "candidate_rmse": candidate,
                                    "rmse_increase": delta, "rmse_gain": -delta,
                                    "relative_rmse_increase": relative if relative is not None and math.isfinite(relative) else None,
                                    "observed_regression": delta > 0, "statistical_significance_assessed": False}
            report["datasets"][role] = {"artifact": ref.to_dict(), "dataset_fingerprint": fingerprint,
                                        "split": "test", "target_count": len(data.plans["test"]),
                                        "overlapping_histories": data.plans["test"].stride < data.plans["test"].sequence_length,
                                        "parent_metrics": results[0], "candidate_metrics": results[1], "comparison": comparison}
    check("temporal_assessment_complete")
    for path in observed:
        require_independent_path(path)
    return report
