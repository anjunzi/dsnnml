"""Paired CPU ONNX field diagnostics, with zero h/c at every test window."""

import hashlib
from contextlib import contextmanager

import numpy as np

from dsnnml.domain.candidate_assessment import validate_assessment
from dsnnml.service.field_candidate_data import open_field_candidate_data
from dsnnml.training.field_candidate_identity import _plans, field_coordinate_identity
from dsnnml.training.streaming_regression import RegressionAccumulator

MAX_TEST_STEPS = 100000


class FieldAssessmentDataError(ValueError):
    """A role-local error, without exposing its path or underlying OS error."""

    def __init__(self, role):
        self.role = role
        super().__init__("invalid field assessment data: " + role)


@contextmanager
def open_field_assessment_data(value, *, parent, stride, check=lambda point: None, read_guard=None):
    """Shared preview/runtime file, spatial and test-work-budget validation."""
    config = parent.config
    spatial = field_coordinate_identity(parent.rbf.source_coords.numpy(), parent.rbf.target_coords.numpy(),
        condition_variables=config.cond_variables, field_variables=config.field_variables,
        check=lambda: check("field_assessment_coordinates"))
    with open_field_candidate_data(value, sequence_length=config.seq_len, stride=stride,
            condition_variables=config.cond_variables, field_variables=config.field_variables,
            check=check, read_guard=read_guard) as (ref, arrays, identity):
        if identity["spatial_sha256"] != spatial:
            raise ValueError("field assessment coordinate identity differs from parent")
        plan = _plans(len(arrays["conditions"]), config.seq_len, stride)[2]
        if plan[5] * config.seq_len > MAX_TEST_STEPS:
            raise ValueError("field assessment test step budget exceeded")
        yield ref, arrays, identity, plan


def validate_field_assessment_files(spec, *, parent, stride, check=lambda point: None):
    """No model execution or writes; return only fully verified role summaries."""
    from dsnnml.inference.storage_scope import require_independent_path

    if not isinstance(spec, dict) or set(spec) != {"retention_data", "adaptation_data"}:
        raise ValueError("field assessment requires both fixed test roles")
    files, observed = {}, {}
    for role in ("retention_data", "adaptation_data"):
        observed[role] = set()

        def guard(path):
            require_independent_path(path)
            observed[role].add(path)

        try:
            with open_field_assessment_data(spec[role], parent=parent, stride=stride,
                                             check=check, read_guard=guard) as (ref, _, _, plan):
                details = {"artifact_id": ref.artifact_id, "checksum": ref.checksum,
                    "test_samples": plan[5] * parent.config.seq_len,
                    "sample_unit": "window_step", "test_windows": plan[5]}
            files[role] = details  # Includes the successful-use exit checksum.
        except (ValueError, OSError) as exc:
            raise FieldAssessmentDataError(role) from exc
    for role, paths in observed.items():
        try:
            for path in paths:
                require_independent_path(path)
        except (ValueError, OSError) as exc:
            raise FieldAssessmentDataError(role) from exc
    return files


def _sessions(models, config, check):
    import onnxruntime as ort

    if any(not isinstance(value, bytes) or not value or len(value) > 128 * 1024 * 1024 for value in models):
        raise ValueError("field assessment requires bounded ONNX bytes")
    names = ["x_t"] + [name + str(i) for i in range(len(config.hidden_dims)) for name in ("h_", "c_")]
    output_names = ["field_t"] + [name + "_new" for name in names[1:]]
    shapes = [[1, config.cond_dim]] + [[1, 1, width] for width in config.hidden_dims for _ in range(2)]
    output_shapes = [[1, config.dense_dim]] + shapes[1:]
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    check("field_assessment_models")
    sessions = [ort.InferenceSession(value, sess_options=options, providers=["CPUExecutionProvider"]) for value in models]
    for session in sessions:
        for values, expected_names, expected_shapes in ((session.get_inputs(), names, shapes),
                                                       (session.get_outputs(), output_names, output_shapes)):
            if (len(values) != len(expected_names) or any(value.name != name or value.type != "tensor(float)"
                    or value.shape != shape for value, name, shape in zip(values, expected_names, expected_shapes))):
                raise ValueError("field assessment requires fixed explicit-state condition-to-field ONNX")
    return sessions, names, shapes, output_shapes


def _test_metrics(runtime, arrays, plan, config, stride, check):
    sessions, names, shapes, output_shapes = runtime
    accumulators = [RegressionAccumulator(list(config.field_variables)) for _ in sessions]
    for start in range(plan[1], plan[2] - config.seq_len + 1, stride):
        states = [[np.zeros(shape, dtype=np.float32) for shape in shapes[1:]] for _ in sessions]
        for row in range(start, start + config.seq_len):
            for index, session in enumerate(sessions):
                check("field_assessment_test_step")
                values = session.run(None, dict(zip(names, [arrays["conditions"][row:row + 1], *states[index]])))
                if any(value.dtype != np.float32 or list(value.shape) != shape or not np.isfinite(value).all()
                       for value, shape in zip(values, output_shapes)):
                    raise ValueError("field assessment nonfinite or invalid output/state")
                states[index] = values[1:]
                accumulators[index].update(values[0].reshape(-1, config.n_vars),
                                            arrays["dense_fields"][row].reshape(-1, config.n_vars))
    return [accumulator.finalize() for accumulator in accumulators]


def evaluate_field_model(model, artifact, *, parent, stride, check=lambda point: None):
    """Evaluate the delivered candidate on its held-out test windows, not for selection."""
    runtime = _sessions((model,), parent.config, check)
    with open_field_assessment_data(artifact, parent=parent, stride=stride, check=check) as (_, arrays, identity, plan):
        metrics, relative_l2 = _test_metrics(runtime, arrays, plan, parent.config, stride, check)[0]
        result = {"summary": {name: getattr(metrics, name) for name in ("r2", "rmse", "mae", "mape", "max_error")},
                  "per_variable": metrics.per_variable, "dataset_fingerprint": identity,
                  "metric_validity": metrics.metric_validity,
                  "split": "test", "runtime": "onnxruntime_cpu", "window_count": plan[5],
                  "window_timestep_count": plan[5] * parent.config.seq_len,
                  "evaluation_mode": "test_windows_zero_state_each_window",
                  "observation_unit": "window_timestep_node", "overlapping_windows": stride < parent.config.seq_len,
                  "used_for_training_or_selection": False}
        result["summary"]["relative_l2"] = relative_l2
    from dsnnml.training.evaluation_contract import regression_evaluation

    return regression_evaluation(result)


def compare_field_models(parent_model, candidate_model, spec, *, parent, stride, check=lambda point: None):
    """Compare authenticated service models; overlapping windows are not independent samples."""
    from dsnnml.inference.storage_scope import require_independent_path

    observed = set()

    def guard(path):
        require_independent_path(path)
        observed.add(path)

    config = parent.config
    validate_assessment(spec, {"condition_variables": config.cond_variables,
        "field_variables": config.field_variables}, "FieldSurrogate")
    models = (parent_model, candidate_model)
    runtime = _sessions(models, config, check)
    report = {"schema_version": "1.0", "status": "review_required", "runtime": "onnxruntime_cpu",
              "evaluation_mode": "test_windows_zero_state_each_window", "observation_unit": "window_timestep_node",
              "used_for_training_or_selection": False, "source_independence_verified": False,
              "production_approved": False, "auto_publish": False,
              "model_sha256": dict(zip(("parent", "candidate"), (hashlib.sha256(value).hexdigest() for value in models))),
              "datasets": {}}
    for role in ("retention_data", "adaptation_data"):
        with open_field_assessment_data(spec[role], parent=parent, stride=stride,
                                         check=check, read_guard=guard) as (ref, arrays, identity, plan):
            results = [metrics.per_variable for metrics, _ in _test_metrics(runtime, arrays, plan, config, stride, check)]
            comparison = {name: {"parent_rmse": results[0][name]["rmse"], "candidate_rmse": results[1][name]["rmse"],
                "rmse_increase": results[1][name]["rmse"] - results[0][name]["rmse"],
                "statistical_significance_assessed": False} for name in config.field_variables}
            report["datasets"][role] = {"artifact": ref.to_dict(), "dataset_fingerprint": identity,
                "split": "test", "window_count": plan[5], "window_timestep_count": plan[5] * config.seq_len,
                "overlapping_windows": stride < config.seq_len, "parent_metrics": results[0],
                "candidate_metrics": results[1], "comparison": comparison}
    check("field_assessment_complete")
    for path in observed:
        require_independent_path(path)
    return report
