"""Post-selection paired CNN evaluation; never fits, selects, or publishes models."""

import hashlib
import math
from contextlib import contextmanager

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.candidate_assessment import validate_assessment


def _digest(path, check):
    from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES

    digest = hashlib.sha256()
    size = 0
    check("candidate_assessment_hash_open")
    with path.open("rb") as stream:
        while True:
            check("candidate_assessment_hash")
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_UNCOMPRESSED_BYTES + 65536:
                raise ValueError("assessment dataset exceeds size budget")
            digest.update(chunk)
    check("candidate_assessment_hash_complete")
    return digest.hexdigest()


@contextmanager
def open_assessment_dataset(value, parameters, *, workspace=None, check=lambda point: None, read_guard=None):
    """Open one structurally validated artifact and verify its digest before/after use.

    Caller validates the full assessment metadata via validate_assessment first.
    This shared reader checks all six arrays; consumers evaluate only test rows.
    """
    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES, open_cnn_dataset

    check("candidate_assessment_dataset")
    ref = ArtifactRef.from_value(value)
    path = ref.local_uri_path()
    guard = require_independent_path if read_guard is None else read_guard
    if path is not None:
        guard(path)
    if path is None or not path.is_file() or path.stat().st_size > MAX_UNCOMPRESSED_BYTES + 65536:
        raise ValueError("assessment requires a bounded local NPZ")

    def checked(point):
        check(point)
        guard(path)

    expected = ref.checksum[7:].lower()
    if _digest(path, checked) != expected:
        raise ValueError("assessment dataset checksum mismatch")
    with open_cnn_dataset(path, parameters, workspace=workspace,
                          cancellation_check=lambda: checked("candidate_assessment_read")) as data:
        from dsnnml.domain.cnn_sample_provenance import validate_dataset_rows

        validate_dataset_rows(ref, data)
        checked("candidate_assessment_loaded")
        yield ref, data
    if _digest(path, checked) != expected:
        raise ValueError("assessment dataset changed during evaluation")


def compare_models(parent_model, candidate_model, spec, parameters, *, workspace=None, check=lambda point: None,
                   training_artifact=None):
    """Compare two frozen ONNX byte strings over each artifact's test split only.

    Same rows and physical axes for both models; batchwise float64 metrics.
    Dataset files are bounded and rehashed after use; no confidence or approval claim.
    """
    import numpy as np
    import onnxruntime as ort

    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.training.streaming_regression import RegressionAccumulator

    validate_assessment(spec, parameters)
    from dsnnml.domain.cnn_sample_provenance import check_candidate_samples

    sample_evidence = check_candidate_samples(spec, training_artifact)
    observed_paths = set()
    if sample_evidence["status"] == "declared_ids_disjoint" and training_artifact is not None:
        value = training_artifact.to_dict() if hasattr(training_artifact, "to_dict") else training_artifact
        with open_assessment_dataset(value, parameters, workspace=workspace, check=check) as (ref, _):
            observed_paths.add(ref.local_uri_path())  # Row evidence only; never fit.
    if any(not isinstance(model, bytes) or len(model) > 128 * 1024 * 1024 for model in (parent_model, candidate_model)):
        raise ValueError("assessment models require bounded ONNX bytes")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    sessions = [ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
                for model in (parent_model, candidate_model)]
    from math import prod

    from dsnnml.domain.cnn_geometry import spatial_shape
    width = len(parameters["input_variables"]) * prod(spatial_shape(parameters))
    for session in sessions:
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)"
                or len(inputs[0].shape) != 2 or inputs[0].shape[1] != width):
            raise ValueError("assessment requires compatible stateless CNN ONNX inputs")
    report = {"schema_version": "1.0", "status": "review_required", "runtime": "onnxruntime_cpu",
              "model_sha256": {"parent": hashlib.sha256(parent_model).hexdigest(),
                               "candidate": hashlib.sha256(candidate_model).hexdigest()},
              "used_for_training_or_selection": False, "source_independence_verified": False,
              "production_approved": False, "auto_publish": False,
              "scope": "fixed_test_splits_empirical_comparison", "datasets": {}}
    report["sample_separation"] = sample_evidence
    for role, value in spec.items():
        accumulators = [RegressionAccumulator(parameters["output_variables"]) for _ in sessions]
        with open_assessment_dataset(value, parameters, workspace=workspace, check=check) as (ref, data):
            observed_paths.add(ref.local_uri_path())
            # Bound both row count and flattened elements copied per inference.
            batch_size = max(1, min(64, 262144 // width))
            for start in range(0, len(data.test_grids), batch_size):
                check("candidate_assessment_batch")
                grids = np.array(data.test_grids[start:start + batch_size], copy=True)
                flat = grids.reshape(len(grids), width)
                targets = data.test_targets[start:start + len(grids)]
                for session, accumulator in zip(sessions, accumulators):
                    check("candidate_assessment_model")
                    predictions = session.run(None, {session.get_inputs()[0].name: flat})[0]
                    accumulator.update(predictions, targets)
            scores = [accumulator.finalize()[0] for accumulator in accumulators]
            differences = {}
            for name in parameters["output_variables"]:
                parent, candidate = (score.per_variable[name]["rmse"] for score in scores)
                delta = candidate - parent
                relative = delta / parent if parent > 0 else None
                if relative is not None and not math.isfinite(relative):
                    relative = None
                differences[name] = {"parent_rmse": parent, "candidate_rmse": candidate,
                    "rmse_increase": delta, "rmse_gain": -delta, "relative_rmse_increase": relative,
                    "observed_regression": delta > 0, "statistical_significance_assessed": False}
            report["datasets"][role] = {"artifact": ref.to_dict(), "split": "test", "sample_count": len(data.test_grids),
                "parent_metrics": scores[0].per_variable, "candidate_metrics": scores[1].per_variable,
                "comparison": differences}
    check("candidate_assessment_complete")
    for path in observed_paths:
        require_independent_path(path)
    return report


def assess_candidate(context, parameters, candidate_path):
    from dsnnml.inference.storage_scope import require_independent_path
    from dsnnml.service.candidate_parent import _read_file

    spec = parameters["incremental"]
    root = context.runtime.local_workspace()
    parent = root.parent / spec["parent_job_id"] / "onnx/blackbox_step.onnx"
    require_independent_path(parent)
    require_independent_path(candidate_path)
    if parent.resolve() != parent or not parent.is_file() or parent.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("assessment parent must be a bounded service-owned model")
    if candidate_path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("assessment candidate model exceeds size budget")
    parent_bytes = _read_file(parent, 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                              read_guard=require_independent_path)
    if hashlib.sha256(parent_bytes).hexdigest() != spec["model_sha256"]:
        raise ValueError("assessment parent model checksum mismatch")

    def check(point):
        if context.cancellation_token is not None:
            context.cancellation_token.raise_if_requested(point)

    candidate_bytes = _read_file(candidate_path, 128 * 1024 * 1024, missing_code="PARENT_ARTIFACT_MISSING",
                                 read_guard=require_independent_path)
    report = compare_models(parent_bytes, candidate_bytes, spec["assessment"], parameters,
                            workspace=root, check=check, training_artifact=context.inputs["training_data"])
    for path in (parent, candidate_path):
        require_independent_path(path)
    return report
