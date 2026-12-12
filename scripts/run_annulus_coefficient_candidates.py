"""Compare frozen-basis coefficient regressors using only the annulus validation partition."""

import argparse
import io
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from dsnnml.domain.field_geometry import field_split_sizes
from scripts.diagnose_frozen_benchmarks import session
from scripts.run_annulus_field_benchmark import SPLIT_SEED, write_json
from scripts.run_annulus_selection import RIDGE, load_selection, sha

SELECTION_SHA = "91b1fb9ed3e411231ce58cd8b31bad4d66cb74008c53923da2ca34ebeeaed8fe"
CANDIDATES = {"ridge_linear": 1, "ridge_quadratic": 2}


def features(conditions, degree):
    if (conditions.ndim != 2 or conditions.shape[1] != 4
            or degree not in (1, 2) or not np.isfinite(conditions).all()):
        raise ValueError("coefficient regression requires finite four-column conditions and degree 1 or 2")
    x = conditions.astype(np.float64)
    columns = [np.ones(len(x)), *x.T]
    if degree == 2:
        columns.extend(x[:, i] * x[:, j] for i, j in combinations_with_replacement(range(4), 2))
    return np.column_stack(columns)


def fit_coefficients(train_x, train_coeff, degree):
    matrix = features(train_x, degree)
    penalty = np.diag([0., *([RIDGE] * (matrix.shape[1] - 1))])
    return np.linalg.solve(matrix.T @ matrix + penalty, matrix.T @ train_coeff)


def metrics(predicted, target, basis, mean):
    if predicted.shape != target.shape or not np.isfinite(predicted).all():
        raise ValueError("invalid annulus validation field")
    error = predicted.astype(np.float64) - target
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
        relative_l2=float((np.linalg.norm(error, axis=1) / np.linalg.norm(target - mean, axis=1).clip(1e-12)).mean()),
        coefficient_rmse_by_mode=np.sqrt(np.square(error @ basis).mean(axis=0)).tolist())


def run(workspace, output):
    import onnx  # noqa: F401 -- native initialization order
    import torch

    report, selection_sha, data, gnn, pod = load_selection(workspace)
    if selection_sha != SELECTION_SHA:
        raise ValueError("original annulus validation selection changed")
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="annulus-coefficient-models-v1", candidates=CANDIDATES,
        ridge_penalty=RIDGE, intercept_penalized=False, selection=SELECTION_SHA, pod_sha256=report["selected_pod_sha256"],
        feature_order="intercept, four original columns, then lexicographic products i<=j",
        ranking=["field_relative_l2", "field_rmse", "lower_degree"], frozen_gnn_diagnostic_only=True,
        independent_evaluation_used=False))
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        x, y = archive["conditions"], archive["fields"]
    tr, va, _ = field_split_sizes(len(x), .70, .15)
    indices = torch.randperm(len(x), generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    train, val = indices[:tr], indices[tr:tr + va]
    state = torch.load(io.BytesIO(pod), map_location="cpu", weights_only=True)["state_dict"]
    basis = state["basis"].numpy().astype(np.float64)
    mean = state["field_mean"].numpy().astype(np.float64)
    if basis.shape != (y.shape[1], 4):
        raise ValueError("coefficient comparison requires the original rank-four POD")
    np.testing.assert_allclose(y[train].mean(axis=0, dtype=np.float64), mean, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(basis.T @ basis, np.eye(4), rtol=1e-5, atol=1e-5)
    fit_target = (y[train] - mean) @ basis
    results, weights = {}, {}
    for name, degree in CANDIDATES.items():
        weights[name] = fit_coefficients(x[train], fit_target, degree)
        predicted = (features(x[val], degree) @ weights[name]) @ basis.T + mean
        results[name] = metrics(predicted, y[val], basis, mean)
    winner = min(results, key=lambda k: (results[k]["relative_l2"], results[k]["rmse"], CANDIDATES[k]))
    runtime = session(gnn)
    gnn_field, = runtime.run(None, {runtime.get_inputs()[0].name: x[val]})
    frozen = output / "selected_coefficients.npz"
    np.savez_compressed(frozen, degree=np.asarray(CANDIDATES[winner]), weights=weights[winner], basis=basis, mean=mean)
    destination = output / "selection_report.json"
    write_json(destination, dict(status="validation_only", selected=winner, candidates=results,
        frozen_gnn=metrics(gnn_field, y[val], basis, mean), fit_rows=tr, validation_rows=va, pod_rank=4,
        artifact_sha256=sha(frozen.read_bytes()), protocol_sha256=sha(protocol.read_bytes()),
        source_selection_sha256=SELECTION_SHA, independent_evaluation_used=False, gnn_retrained=False))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.workspace, args.output))
