"""Attribute frozen GNN field errors on the original validation partition only."""

import argparse
import io
from pathlib import Path

import numpy as np

from dsnnml.domain.field_geometry import field_split_sizes
from scripts.diagnose_frozen_benchmarks import session
from scripts.run_annulus_field_benchmark import SPLIT_SEED, write_json
from scripts.run_annulus_selection import RIDGE, load_selection


def decompose(target, predicted, basis, mean):
    if target.ndim != 2 or predicted.shape != target.shape or not all(
        np.isfinite(a).all() for a in (target, predicted, basis, mean)
    ):
        raise ValueError("POD decomposition requires finite aligned fields")
    target, predicted = (a.astype(np.float64) - mean for a in (target, predicted))
    gram = basis.T @ basis
    np.testing.assert_allclose(gram, np.eye(len(gram)), rtol=1e-5, atol=1e-5)
    true_coeff = np.linalg.solve(gram, (target @ basis).T).T
    predicted_coeff = np.linalg.solve(gram, (predicted @ basis).T).T
    projected_target, projected_prediction = true_coeff @ basis.T, predicted_coeff @ basis.T
    truncation = target - projected_target
    coefficient_error = projected_target - projected_prediction
    outside = predicted - projected_prediction
    error = target - predicted
    def mean_square(a):
        return float(np.square(a).mean())

    full_mse = mean_square(error)
    coefficient_mse = mean_square(coefficient_error)
    outside_mse = mean_square(outside)
    remainder_mse = mean_square(truncation - outside)
    np.testing.assert_allclose(full_mse, coefficient_mse + remainder_mse, rtol=1e-10, atol=1e-12)
    return dict(full_rmse=float(np.sqrt(full_mse)), pod_oracle_rmse=float(np.sqrt(mean_square(truncation))),
        retained_coefficient_field_rmse=float(np.sqrt(coefficient_mse)), prediction_outside_pod_rmse=float(np.sqrt(outside_mse)),
        retained_coefficient_mse_share=coefficient_mse / full_mse if full_mse else None,
        orthogonal_remainder_mse=remainder_mse, coefficient_rmse_by_mode=np.sqrt(np.square(true_coeff - predicted_coeff).mean(axis=0)).tolist())


def run(workspace, output):
    import onnx  # noqa: F401 -- establish native initialization order
    import torch

    report, evidence_hash, dataset, model, pod = load_selection(workspace)
    with np.load(io.BytesIO(dataset), allow_pickle=False) as arrays:
        x, y = arrays["conditions"], arrays["fields"]
    tr, va, _ = field_split_sizes(len(x), .70, .15)
    indices = torch.randperm(len(x), generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    train, val = indices[:tr], indices[tr:tr + va]
    state = torch.load(io.BytesIO(pod), map_location="cpu", weights_only=True)["state_dict"]
    basis = state["basis"].numpy().astype(np.float64)
    mean = state["field_mean"].numpy().astype(np.float64)
    np.testing.assert_allclose(y[train].mean(axis=0, dtype=np.float64), mean, rtol=1e-5, atol=1e-7)
    rank = basis.shape[1]
    x_train = np.column_stack((np.ones(tr), x[train]))
    x_val = np.column_stack((np.ones(va), x[val]))
    penalty = np.diag([0., *([RIDGE] * x.shape[1])])
    weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ ((y[train] - mean) @ basis))
    ridge = (x_val @ weights) @ basis.T + mean
    runtime = session(model)
    gnn, = runtime.run(None, {runtime.get_inputs()[0].name: x[val]})
    output.mkdir(parents=True, exist_ok=False)
    path = output / "diagnostic.json"
    write_json(path, dict(protocol="annulus-pod-error-decomposition-v1", selected=report["selected"],
        selection_report_sha256=evidence_hash, onnx_sha256=report["selected_onnx_sha256"], pod_sha256=report["selected_pod_sha256"],
        validation_rows=va, ridge_fit_rows=tr, pod_rank=rank, independent_eval_used=False, service_auxiliary_scored=False,
        gnn=decompose(y[val], gnn, basis, mean), pod_ridge=decompose(y[val], ridge, basis, mean),
        coefficient_observation="reprojected decoded ONNX field; not an internal tensor read"))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.workspace, args.output))
