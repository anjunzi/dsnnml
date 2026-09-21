"""Fixed-test-window comparison of two already calibrated anomaly detectors."""

import hashlib
import math

from dsnnml.domain.candidate_assessment import validate_assessment
from dsnnml.service.anomaly_candidate_data import open_anomaly_candidate_data
from dsnnml.training.anomaly_metrics import binary_anomaly_report


def compare_anomaly_models(parent_model, candidate_model, spec, parameters, *,
                           parent_threshold, candidate_threshold, workspace=None, check=lambda point: None):
    """Evaluate delivered ONNX models at their own frozen thresholds; never calibrate.

    Only each artifact's test windows contribute to metrics. Data identity and
    shape checks include all arrays; source normality/independence remain external.
    """
    import numpy as np
    import onnxruntime as ort

    validate_assessment(spec, parameters, "TransformerAnomalyDetector")
    if type(parameters.get("seq_len")) is not int or parameters["seq_len"] < 2:
        raise ValueError("anomaly assessment requires a valid seq_len")
    models = (parent_model, candidate_model)
    if any(not isinstance(value, bytes) or not value or len(value) > 128 * 1024 * 1024 for value in models):
        raise ValueError("anomaly assessment requires bounded ONNX bytes")
    thresholds = []
    for value in (parent_threshold, candidate_threshold):
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= np.finfo(np.float32).max:
            raise ValueError("anomaly assessment thresholds must be finite nonnegative float32 values")
        thresholds.append(float(np.float32(value)))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    check("anomaly_assessment_models")
    sessions = [ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"]) for model in models]
    width = parameters["seq_len"] * len(parameters["sensor_variables"])
    for session in sessions:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if ([value.name for value in inputs] != ["windows"] or [value.name for value in outputs] != ["anomaly_results"]
                or inputs[0].type != "tensor(float)" or outputs[0].type != "tensor(float)"
                or len(inputs[0].shape) != 2 or len(outputs[0].shape) != 2
                or inputs[0].shape[1] != width or outputs[0].shape[1] != 2
                or not isinstance(inputs[0].shape[0], str) or not isinstance(outputs[0].shape[0], str)):
            raise ValueError("anomaly assessment requires compatible stateless dynamic-batch ONNX signatures")
    report = {"schema_version": "1.0", "status": "review_required", "runtime": "onnxruntime_cpu",
              "scope": "fixed_test_windows_empirical_comparison", "observation_unit": "window",
              "threshold_policy": "each_delivered_model_fixed_threshold",
              "thresholds": dict(zip(("parent", "candidate"), thresholds)),
              "model_sha256": dict(zip(("parent", "candidate"), (hashlib.sha256(value).hexdigest() for value in models))),
              "used_for_training_or_selection": False, "source_independence_verified": False,
              "production_approved": False, "auto_publish": False, "datasets": {}}
    for role, value in spec.items():
        with open_anomaly_candidate_data(value, parameters, workspace=workspace, check=check) as (ref, data, fingerprint):
            count = len(data.test_windows)
            scores = [np.empty(count, dtype=np.float32) for _ in sessions]
            batch_size = max(1, min(64, 262144 // width))
            for start in range(0, count, batch_size):
                batch = np.array(data.test_windows[start:start + batch_size], copy=True).reshape(-1, width)
                for index, session in enumerate(sessions):
                    check("anomaly_assessment_batch")
                    result = session.run(None, {"windows": batch})[0]
                    if (result.dtype != np.float32 or result.shape != (len(batch), 2)
                            or not np.isfinite(result).all() or np.any(result[:, 0] < 0)
                            or not np.array_equal(result[:, 1], result[:, 0] > thresholds[index])):
                        raise ValueError("anomaly assessment scores/decisions do not match the fixed threshold")
                    scores[index][start:start + len(batch)] = result[:, 0]
            reports = [binary_anomaly_report(values, data.test_labels, threshold)
                       for values, threshold in zip(scores, thresholds)]
            comparison = {}
            for name, parent_value in reports[0]["metrics"].items():
                candidate_value = reports[1]["metrics"][name]
                direction = "lower_is_better" if name == "false_positive_rate" else "higher_is_better"
                change = candidate_value - parent_value
                improvement = -change if direction == "lower_is_better" else change
                comparison[name] = {"parent_value": parent_value, "candidate_value": candidate_value,
                                    "value_change": change, "improvement": improvement, "direction": direction,
                                    "observed_regression": improvement < 0, "statistical_significance_assessed": False}
            details = {"artifact": ref.to_dict(), "split": "test", "sample_count": count, "window_count": count,
                       "dataset_fingerprint": fingerprint, "parent_metrics": reports[0]["metrics"],
                       "candidate_metrics": reports[1]["metrics"],
                       "parent_confusion_matrix": reports[0]["confusion_matrix"],
                       "candidate_confusion_matrix": reports[1]["confusion_matrix"], "comparison": comparison}
        report["datasets"][role] = details
    check("anomaly_assessment_complete")
    return report
