"""Independent manufactured-reference validation of a frozen joint POD artifact."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import pinned
from scripts.run_annulus_coefficient_candidates import features, metrics
from scripts.run_annulus_field_benchmark import reference_arrays, write_json
from scripts.run_annulus_selection import ensure_disjoint, sha
from scripts.verify_annulus_physics_shift import harmonic_field

REPORT_SHA = "c0768f1161ac4b31acfc17d5213af0255f52bc2087d73139301e3489b2605c81"
MODEL_SHA = "cb5fd22a675f6a2dc98203fff3d04e85d6e8b94656722ae3bfdd8cd1b6a75ed5"
SEED, ROWS = 2026120403, 128


def load_artifact(payload):
    with np.load(io.BytesIO(payload), allow_pickle=False) as archive:
        required = {"rank", "basis", "mean", "original_weights", "harmonic_weights"}
        if set(archive.files) != required:
            raise ValueError("unexpected joint POD artifact members")
        arrays = {key: archive[key] for key in required}
    if arrays["rank"].shape != () or arrays["rank"].dtype.kind not in "iu" or int(arrays["rank"]) != 8:
        raise ValueError("joint POD artifact requires rank eight")
    for key, shape in (("basis", (512, 8)), ("mean", (512,)), ("original_weights", (15, 8)), ("harmonic_weights", (15, 8))):
        value = arrays[key]
        if value.shape != shape or value.dtype != np.float64 or not np.isfinite(value).all():
            raise ValueError("invalid joint POD parameter: " + key)
    np.testing.assert_allclose(arrays["basis"].T @ arrays["basis"], np.eye(8), atol=1e-10)
    return arrays


def predict(artifact, conditions, regime):
    if regime not in {"original", "harmonic"}:
        raise ValueError("explicit known reference regime required")
    return (features(conditions, 2) @ artifact[regime + "_weights"]) @ artifact["basis"].T + artifact["mean"]


def run(candidate, output):
    report = json.loads(pinned(candidate / "selection_report.json", REPORT_SHA))
    if (report["selected_rank"] != 8 or report["artifact_sha256"] != MODEL_SHA
            or report["independent_evaluation_used"] is not False or report["train_only_basis"] is not True):
        raise ValueError("unexpected joint POD selection provenance")
    artifact = load_artifact(pinned(candidate / "selected_joint_basis.npz", MODEL_SHA))
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="annulus-joint-pod-independent-v1", seed=SEED, rows=ROWS,
        selection_report_sha256=REPORT_SHA, artifact_sha256=MODEL_SHA, known_regime_required=True,
        primary="worst_regime_field_rmse", refit=False, reference="manufactured analytic only"))
    conditions, original = reference_arrays(ROWS, SEED)
    previous = [np.random.default_rng(seed).uniform(-1, 1, (count, 4)).astype(np.float32)
                for seed, count in ((31, 512), (2026112901, 512), (2026112902, 128),
                                    (2026120401, 128), (2026120402, 128))]
    ensure_disjoint(conditions, *previous)
    targets = {"original": original.astype(np.float64), "harmonic": harmonic_field(conditions)}
    scores = {}
    for regime, target in targets.items():
        selected = predict(artifact, conditions, regime)
        wrong = predict(artifact, conditions, "harmonic" if regime == "original" else "original")
        scores[regime] = dict(correct_regime=metrics(selected, target, artifact["basis"], artifact["mean"]),
            wrong_regime_diagnostic=metrics(wrong, target, artifact["basis"], artifact["mean"]),
            training_mean=metrics(np.broadcast_to(artifact["mean"], target.shape), target, artifact["basis"], artifact["mean"]))
    data = output / "independent_reference.npz"
    np.savez_compressed(data, conditions=conditions, **{name + "_fields": value for name, value in targets.items()})
    destination = output / "comparison_report.json"
    write_json(destination, dict(protocol_sha256=sha(protocol.read_bytes()), artifact_sha256=MODEL_SHA,
        evaluation_npz_sha256=sha(data.read_bytes()), scores=scores, independent_conditions=ROWS,
        worst_regime_rmse=max(v["correct_regime"]["rmse"] for v in scores.values()),
        refit=False, unknown_regime_supported=False, service_registered=False))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.candidate, args.output))
