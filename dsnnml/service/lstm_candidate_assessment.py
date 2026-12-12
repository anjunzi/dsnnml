"""Empirical paired ONNX evaluation with independent LSTM test-window states."""

import hashlib
import math

from dsnnml.service.lstm_candidate_data import open_lstm_candidate_data


def _sessions(models, configuration):
    import onnxruntime as ort

    if any(not isinstance(model, bytes) or not model or len(model) > 128 * 1024 * 1024 for model in models):
        raise ValueError("LSTM assessment requires bounded ONNX bytes")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
                for model in models]
    names = [name for index in range(len(configuration["hidden_dims"])) for name in (f"h_{index}", f"c_{index}")]
    widths = [width for width in configuration["hidden_dims"] for _ in range(2)]
    for session in sessions:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if ([value.name for value in inputs] != ["x_t", *names]
                or [value.name for value in outputs] != ["y_t", *(name + "_new" for name in names)]):
            raise ValueError("LSTM assessment requires matching stateful ONNX signatures")
        for value, width, rank in zip(inputs + outputs,
                                      [configuration["input_dim"], *widths, configuration["output_dim"], *widths],
                                      [2, *([3] * len(names)), 2, *([3] * len(names))]):
            if (value.type != "tensor(float)" or len(value.shape) != rank or value.shape[-1] != width
                    or any(dimension != 1 and not isinstance(dimension, str) for dimension in value.shape[:-1])):
                raise ValueError("LSTM assessment ONNX state dimensions do not match parent")
    return sessions, names, widths


def compare_lstm_models(parent_model, candidate_model, spec, configuration, data_config, *, check=lambda point: None):
    """Use only fixed test windows, resetting every model's state for each window.

    Metrics count window-step observations, including overlap when stride < seq_len.
    No fitting, model selection, thresholding or automatic release is performed.
    """
    import numpy as np

    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.training.streaming_regression import RegressionAccumulator

    if not isinstance(spec, dict) or set(spec) != {"retention_data", "adaptation_data"}:
        raise ValueError("LSTM assessment requires retention_data and adaptation_data")
    if (configuration.get("attention_enabled") is not False
            or configuration["input_variables"] != data_config.input_variables
            or configuration["output_variables"] != data_config.output_variables
            or configuration["seq_len"] != data_config.seq_len):
        raise ValueError("LSTM assessment window or variable configuration mismatch")
    check("lstm_assessment_models")
    sessions, state_names, state_widths = _sessions((parent_model, candidate_model), configuration)
    report = {"schema_version": "1.0", "status": "review_required", "runtime": "onnxruntime_cpu",
              "model_sha256": {"parent": hashlib.sha256(parent_model).hexdigest(),
                               "candidate": hashlib.sha256(candidate_model).hexdigest()},
              "used_for_training_or_selection": False, "source_independence_verified": False,
              "production_approved": False, "auto_publish": False,
              "scope": "fixed_test_windows_empirical_comparison", "state_reset": "each_window",
              "observation_unit": "window_step", "overlapping_observations": data_config.stride < data_config.seq_len,
              "datasets": {}}
    observed_paths = set()
    for role, value in spec.items():
        accumulators = [RegressionAccumulator(data_config.output_variables) for _ in sessions]
        with open_lstm_candidate_data(value, data_config, check=check) as (ref, loaders, fingerprint):
            observed_paths.add(ref.local_uri_path())
            inputs, targets = loaders[2].dataset.tensors
            for window, actual in zip(inputs, targets):
                # A window is an independent training/evaluation example, not continuation of its neighbor.
                states = [{name: np.zeros((1, 1, width), dtype=np.float32)
                           for name, width in zip(state_names, state_widths)} for _ in sessions]
                for row, target in zip(window.numpy(), actual.numpy()):
                    for index, (session, accumulator) in enumerate(zip(sessions, accumulators)):
                        check("lstm_assessment_step")
                        result = session.run(None, {"x_t": row[None, :], **states[index]})
                        accumulator.update(result[0], target[None, :])
                        states[index] = dict(zip(state_names, result[1:]))
            scores = [accumulator.finalize()[0].per_variable for accumulator in accumulators]
            comparison = {}
            for name in data_config.output_variables:
                parent, candidate = scores[0][name]["rmse"], scores[1][name]["rmse"]
                delta = candidate - parent
                relative = delta / parent if parent > 0 else None
                comparison[name] = {"parent_rmse": parent, "candidate_rmse": candidate,
                                    "rmse_increase": delta, "rmse_gain": -delta,
                                    "relative_rmse_increase": relative if relative is not None and math.isfinite(relative) else None,
                                    "observed_regression": delta > 0, "statistical_significance_assessed": False}
            result = {"artifact": ref.to_dict(), "split": "test", "window_count": len(inputs),
                      "sample_count": accumulators[0].sample_count, "window_dataset_fingerprint": fingerprint,
                      "parent_metrics": scores[0], "candidate_metrics": scores[1], "comparison": comparison}
        # Publish a role only after the reader's final hash check.
        report["datasets"][role] = result
    check("lstm_assessment_complete")
    for path in observed_paths:
        require_independent_path(path)
    return report
