"""Score frozen annulus coefficient regression on new analytic conditions, without fitting."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.run_annulus_coefficient_candidates import SELECTION_SHA, features, metrics
from scripts.run_annulus_field_benchmark import reference_arrays, write_json
from scripts.run_annulus_selection import (
    EVALUATION_ROWS,
    EVALUATION_SEED,
    ensure_disjoint,
    load_selection,
    sha,
)

CANDIDATE_SHA = "0dc02be42d35d50cf1fdfc181cc2629226b115e0b238f72e144c6227c28594a4"
WEIGHTS_SHA = "61db25020912b6124b4c8fa5149048c5dd6438714b1f69ba31a6e4c783c5d215"
EVAL_SEED, ROWS = 2026120401, 128


def load_regressor(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        if set(archive.files) != {"degree", "weights", "basis", "mean"}:
            raise ValueError("unexpected frozen coefficient archive members")
        degree, weights, basis, mean = (archive[k] for k in ("degree", "weights", "basis", "mean"))
    if (degree.shape != () or degree.dtype.kind not in "iu" or int(degree) != 2
            or weights.shape != (15, 4) or basis.shape != (512, 4) or mean.shape != (512,)
            or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (weights, basis, mean))):
        raise ValueError("invalid frozen rank-four quadratic coefficients")
    np.testing.assert_allclose(basis.T @ basis, np.eye(4), atol=1e-5, rtol=1e-5)
    return weights, basis, mean


def proposed_conditions(prior, count=ROWS):
    conditions, field = reference_arrays(count, EVAL_SEED)
    historical = np.random.default_rng(31).uniform(-1, 1, (512, 4)).astype(np.float32)
    earlier_evaluation = np.random.default_rng(EVALUATION_SEED).uniform(-1, 1, (EVALUATION_ROWS, 4)).astype(np.float32)
    ensure_disjoint(conditions, prior, historical, earlier_evaluation)
    return conditions, field


def run(source, candidate, output):
    selection, previous_sha, dataset, gnn, _ = load_selection(source)
    report = json.loads(pinned(candidate / "selection_report.json", CANDIDATE_SHA))
    if (previous_sha != SELECTION_SHA or report["source_selection_sha256"] != previous_sha
            or report["selected"] != "ridge_quadratic" or report["artifact_sha256"] != WEIGHTS_SHA
            or report["independent_evaluation_used"] is not False):
        raise ValueError("unexpected frozen validation decision")
    weights, basis, mean = load_regressor(pinned(candidate / "selected_coefficients.npz", WEIGHTS_SHA))
    with np.load(io.BytesIO(dataset), allow_pickle=False) as archive:
        prior = archive["conditions"]
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="annulus-frozen-quadratic-independent-v1", evaluation_seed=EVAL_SEED,
        rows=ROWS, primary="relative_l2", secondary="rmse", validation_report_sha256=CANDIDATE_SHA,
        coefficient_sha256=WEIGHTS_SHA, gnn_onnx_sha256=selection["selected_onnx_sha256"], refit=False,
        disjoint_from=["original selection data", "initial exploratory data", "previous independent evaluation"],
        comparators=["frozen_gnn", "frozen_training_mean"], analytic_reference_only=True))
    conditions, target = proposed_conditions(prior)
    quadratic = (features(conditions, 2) @ weights) @ basis.T + mean
    baseline = np.broadcast_to(mean, target.shape)
    runtime = session(gnn)
    gnn_field, = runtime.run(None, {runtime.get_inputs()[0].name: conditions})
    data = output / "independent_reference.npz"
    np.savez_compressed(data, conditions=conditions, fields=target)
    result = output / "comparison_report.json"
    write_json(result, dict(protocol_sha256=sha(protocol.read_bytes()), evaluation_npz_sha256=sha(data.read_bytes()),
        rows=ROWS, coefficient_sha256=WEIGHTS_SHA, scores={
            "quadratic_ridge": metrics(quadratic, target, basis, mean),
            "frozen_gnn": metrics(gnn_field, target, basis, mean),
            "frozen_training_mean": metrics(baseline, target, basis, mean)},
        refit=False, old_evaluation_scores_used=False, scope="new_conditions_same_analytic_generator_only"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.source, args.candidate, args.output))
