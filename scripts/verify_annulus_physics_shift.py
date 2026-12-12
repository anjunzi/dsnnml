"""Compare frozen annulus predictors under a manufactured steady diffusion shift."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.run_annulus_coefficient_candidates import SELECTION_SHA, features, metrics
from scripts.run_annulus_field_benchmark import RINGS, SECTORS, reference_arrays, write_json
from scripts.run_annulus_selection import (
    EVALUATION_ROWS,
    EVALUATION_SEED,
    ensure_disjoint,
    load_selection,
    sha,
)
from scripts.verify_annulus_coefficient_followup import (
    CANDIDATE_SHA,
    EVAL_SEED,
    ROWS,
    WEIGHTS_SHA,
    load_regressor,
)

SHIFT_SEED, INNER = 2026120402, .35


def radial_mode(radius, order):
    inner_power = INNER ** (2 * order)
    return (radius**order - inner_power * radius**-order) / (1 - inner_power)


def harmonic_field(conditions):
    """The unique Dirichlet harmonic extension of the original outer-boundary modes."""
    radius = np.linspace(INNER, 1., RINGS)[None, :, None]
    theta = (2 * np.pi * np.arange(SECTORS) / SECTORS)[None, None, :]
    a, b, c, d = (v[:, None, None] for v in conditions.T.astype(np.float64))
    return (radial_mode(radius, 1) * (a * np.cos(theta) + .35 * c**2 * np.sin(theta))
            + radial_mode(radius, 2) * b * np.sin(2 * theta)
            + radial_mode(radius, 3) * .45 * c * d * np.cos(3 * theta)).reshape(len(conditions), -1)


def run(source, candidate, output):
    selection, previous_sha, dataset, gnn, _ = load_selection(source)
    report = json.loads(pinned(candidate / "selection_report.json", CANDIDATE_SHA))
    if (previous_sha != SELECTION_SHA or report["source_selection_sha256"] != previous_sha
            or report["selected"] != "ridge_quadratic" or report["artifact_sha256"] != WEIGHTS_SHA):
        raise ValueError("unexpected frozen validation decision")
    weights, basis, mean = load_regressor(pinned(candidate / "selected_coefficients.npz", WEIGHTS_SHA))
    with np.load(io.BytesIO(dataset), allow_pickle=False) as archive:
        prior = archive["conditions"]

    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="annulus-harmonic-mechanism-shift-v1", seed=SHIFT_SEED, rows=ROWS,
        rank=4, coefficient_sha256=WEIGHTS_SHA, gnn_onnx_sha256=selection["selected_onnx_sha256"],
        control="original analytic radial profiles", changed="Laplace equation; same outer trace; zero inner trace",
        metric="field RMSE and relative L2 centered at frozen training mean", refit=False,
        fresh_conditions=True, reference="manufactured analytic; not CFD or measured"))
    conditions, control = reference_arrays(ROWS, SHIFT_SEED)
    previous_groups = [np.random.default_rng(seed).uniform(-1, 1, (count, 4)).astype(np.float32)
                       for seed, count in ((31, 512), (EVALUATION_SEED, EVALUATION_ROWS), (EVAL_SEED, ROWS))]
    ensure_disjoint(conditions, prior, *previous_groups)
    shifted = harmonic_field(conditions)
    np.testing.assert_allclose(shifted.reshape(-1, RINGS, SECTORS)[:, 0], 0, atol=1e-12)
    np.testing.assert_allclose(shifted.reshape(-1, RINGS, SECTORS)[:, -1],
                               control.reshape(-1, RINGS, SECTORS)[:, -1], atol=1e-7, rtol=1e-7)

    runtime = session(gnn)
    gnn_field, = runtime.run(None, {runtime.get_inputs()[0].name: conditions})
    predictions = {"quadratic_ridge": (features(conditions, 2) @ weights) @ basis.T + mean,
                   "frozen_gnn": gnn_field, "frozen_training_mean": np.broadcast_to(mean, control.shape)}

    def score(target):
        coeff = np.linalg.solve(basis.T @ basis, ((target - mean) @ basis).T).T
        floor = float(np.sqrt(np.square(coeff @ basis.T + mean - target).mean()))
        return dict(pod_projection_floor_rmse=floor,
                    models={name: metrics(value, target, basis, mean) for name, value in predictions.items()})

    data = output / "paired_reference.npz"
    np.savez_compressed(data, conditions=conditions, original_fields=control, harmonic_fields=shifted)
    result = output / "comparison_report.json"
    write_json(result, dict(protocol_sha256=sha(protocol.read_bytes()), dataset_sha256=sha(data.read_bytes()),
        independent_conditions=ROWS, original_reference=score(control), harmonic_reference=score(shifted),
        refit=False, scope="manufactured_mechanism_shift_not_physical_validation"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.source, args.candidate, args.output))
