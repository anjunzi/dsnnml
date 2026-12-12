"""Train-only joint POD coverage comparison across two known analytic regimes."""

import argparse
import io
from pathlib import Path

import numpy as np

from dsnnml.domain.field_geometry import field_split_sizes
from scripts.run_annulus_coefficient_candidates import SELECTION_SHA, features, fit_coefficients
from scripts.run_annulus_field_benchmark import SPLIT_SEED, write_json
from scripts.run_annulus_selection import load_selection, sha
from scripts.verify_annulus_physics_shift import harmonic_field

RANKS = (4, 8)


def fit_joint(fields):
    stacked = np.concatenate(fields).astype(np.float64)
    if stacked.ndim != 2 or not np.isfinite(stacked).all():
        raise ValueError("joint POD requires finite training snapshots")
    mean = stacked.mean(axis=0)
    _, singular, vt = np.linalg.svd(stacked - mean, full_matrices=False)
    return mean, vt.T, singular


def choose_rank(results):
    return min(results, key=lambda k: (results[k]["worst_regime_rmse"], int(k)))


def run(workspace, output):
    import onnx  # noqa: F401 -- native initialization order
    import torch

    _, selection_sha, dataset, _, _ = load_selection(workspace)
    if selection_sha != SELECTION_SHA:
        raise ValueError("original annulus source identity changed")
    with np.load(io.BytesIO(dataset), allow_pickle=False) as source:
        x, original = source["conditions"], source["fields"]
    count, val_count, _ = field_split_sizes(len(x), .7, .15)
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    train, val = order[:count], order[count:count + val_count]
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="annulus-joint-basis-validation-v1", source_selection=selection_sha,
        ranks=RANKS, fit_conditions=count, validation_conditions=val_count, primary="worst_regime_field_rmse",
        known_regimes=["original", "harmonic"], coefficient_degree=2,
        separate_coefficient_map_per_known_regime=True, unknown_regime_supported=False,
        independent_evaluation_used=False))
    fields = {"original": original[train].astype(np.float64), "harmonic": harmonic_field(x[train])}
    targets = {"original": original[val].astype(np.float64), "harmonic": harmonic_field(x[val])}
    mean, full_basis, singular = fit_joint(list(fields.values()))
    results, frozen = {}, {}
    for rank in RANKS:
        basis = full_basis[:, :rank]
        np.testing.assert_allclose(basis.T @ basis, np.eye(rank), atol=1e-10)
        per_regime, weights = {}, {}
        for name, training in fields.items():
            weights[name] = fit_coefficients(x[train], (training - mean) @ basis, 2)
            prediction = (features(x[val], 2) @ weights[name]) @ basis.T + mean
            target = targets[name]
            oracle = ((target - mean) @ basis) @ basis.T + mean
            per_regime[name] = dict(rmse=float(np.sqrt(np.square(prediction - target).mean())),
                mae=float(np.abs(prediction - target).mean()),
                projection_floor_rmse=float(np.sqrt(np.square(oracle - target).mean())))
        key = str(rank)
        results[key] = dict(regimes=per_regime, worst_regime_rmse=max(v["rmse"] for v in per_regime.values()))
        frozen[key] = dict(basis=basis, mean=mean, **{name + "_weights": w for name, w in weights.items()})
    selected = choose_rank(results)
    artifact = output / "selected_joint_basis.npz"
    np.savez_compressed(artifact, rank=np.asarray(int(selected)), **frozen[selected])
    report = output / "selection_report.json"
    write_json(report, dict(selected_rank=int(selected), candidates=results, train_only_basis=True,
        fit_snapshot_count=sum(len(v) for v in fields.values()), fit_conditions=count,
        validation_conditions=val_count, protocol_sha256=sha(protocol.read_bytes()),
        artifact_sha256=sha(artifact.read_bytes()),
        training_effective_rank=int(np.sum(singular > singular[0] * 1e-6)),
        regime_identity_required=True, independent_evaluation_used=False, service_registered=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.workspace, args.output))
