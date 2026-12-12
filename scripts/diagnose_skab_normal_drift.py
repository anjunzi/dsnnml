"""Read-only sensor coverage diagnostics for the frozen broad-normal SKAB candidate."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diagnose_frozen_benchmarks import pinned, session, summarize
from scripts.prepare_skab_benchmark import NORMAL, SENSORS, load_raw, windows
from scripts.verify_etth1_transfer import sha, write_json

DATA_SHA = "aa1e1702d387ea74a0f8a0caad033813be42041f9f778ec748a052e5dcc0162b"
CARD_SHA = "073097ab71381bc732610b2bad7ecbb4f1d58ae7077cc178ccfc5eb3fdf3e391"
MODEL_SHA = "4afbbd10cb56ae83eb080dccf85e7db704b8cf918952653b7c62bea24b2570dc"


def coverage(train, observed, mean, scale):
    if (train.ndim != 3 or observed.ndim != 3 or train.shape[1:] != observed.shape[1:]
            or mean.shape != scale.shape or mean.shape != (train.shape[2],)
            or np.any(scale <= 0) or not all(np.isfinite(a).all() for a in (train, observed, mean, scale))):
        raise ValueError("coverage requires finite aligned windows and positive sensor scales")
    lo, hi = train.min(axis=(0, 1)), train.max(axis=(0, 1))
    z = (observed.astype(np.float64) - mean) / scale
    z2 = np.square(z).mean(axis=(0, 1))
    share = z2 / z2.sum() if z2.sum() else np.zeros_like(z2)
    return [dict(mean_z=float(z[:, :, i].mean()), rms_z=float(np.sqrt(z2[i])),
        p95_abs_z=float(np.quantile(np.abs(z[:, :, i]), .95)),
        outside_training_range_fraction=float(((observed[:, :, i] < lo[i]) | (observed[:, :, i] > hi[i])).mean()),
        standardized_input_energy_share=float(share[i])) for i in range(train.shape[2])]


def run(root, output):
    base = root / "prepared-followup-20261202"
    job = base / "runs/eb4729c00fef"
    card = json.loads(pinned(job / "card.json", CARD_SHA))
    normalization = card["normalization"]
    if normalization["source"] != "train_windows_only" or card["input_variables"] != SENSORS:
        raise ValueError("candidate normalization provenance or sensor order changed")
    mean, scale = (np.asarray(normalization[k], dtype=np.float64) for k in ("mean", "scale"))
    with np.load(io.BytesIO(pinned(base / "candidate.npz", DATA_SHA)), allow_pickle=False) as archive:
        train, calibration = archive["train_windows"], archive["calibration_windows"]
    np.testing.assert_allclose(mean, train.astype(np.float64).mean(axis=(0, 1)), rtol=1e-6, atol=1e-6)
    expected = train.astype(np.float64).std(axis=(0, 1))
    expected = np.where(expected < 1e-6, 1., expected)
    np.testing.assert_allclose(scale, expected, rtol=1e-6, atol=1e-6)
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", MODEL_SHA))
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="skab-normal-sensor-drift-v1", model_sha256=MODEL_SHA, card_sha256=CARD_SHA,
        dataset_sha256=DATA_SHA, probe_rows=[6656, 9000], train_normalization_refit=False,
        labelled_files_read=False, threshold_changed=False,
        input_energy_is_not_reconstruction_error_attribution=True))
    raw = pd.read_csv(io.BytesIO(load_raw(NORMAL, root / "prepared-official-20261202-b/raw")), sep=";")
    probe, _ = windows(raw.iloc[6656:9000], False)
    threshold = card["extra"]["calibration"]["threshold"]
    results = {}
    for name, data in (("calibration", calibration), ("previously_seen_normal_probe", probe)):
        prediction, = runtime.run(None, {"windows": data.reshape(len(data), -1)})
        if prediction.shape != (len(data), 2) or not np.array_equal(prediction[:, 1], prediction[:, 0] > threshold):
            raise ValueError("ONNX decision disagrees with the frozen threshold")
        rows = coverage(train, data, mean, scale)
        results[name] = dict(alarms=summarize(prediction[:, 0], threshold), sensors=[dict(sensor=s, **row) for s, row in zip(SENSORS, rows)])
    destination = output / "diagnostic.json"
    write_json(destination, dict(protocol_sha256=sha(protocol.read_bytes()), normalization_matches_training=True,
        frozen_threshold=threshold, partitions=results, labelled_experiments_used=False,
        limitation="Sensor input energy and drift do not identify reconstruction-error contributions or establish causality."))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.root, args.output))
