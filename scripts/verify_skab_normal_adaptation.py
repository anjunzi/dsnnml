"""One fixed target-normal affine adapter, never a replacement service model."""

import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from dsnnml.training.anomaly_metrics import binary_anomaly_report
from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.prepare_skab_benchmark import COMMIT, ROOT_URL, SENSORS, windows
from scripts.verify_etth1_transfer import sha, write_json
from scripts.verify_skab_new_experiments import (
    CARD_SHA,
    MODEL_SHA,
    official_identities,
    verify_blob,
)
from scripts.verify_skab_prefix_calibration import aggregate_reports

FILES = [f"data/valve1/{i}.csv" for i in (9, 10, 11)]


def fit_prefix(raw):
    # Do not parse the evaluation suffix before freezing normalization and threshold.
    frame = pd.read_csv(io.BytesIO(raw), sep=";", nrows=256)
    if len(frame) != 256 or not frame["anomaly"].eq(0).all():
        raise ValueError("fixed 256-row prefix must be entirely normal")
    fit, _ = windows(frame.iloc[:128], True)
    calibration, _ = windows(frame.iloc[128:256], True)
    if min(len(fit), len(calibration)) < 4:
        raise ValueError("each disjoint normal partition needs at least four windows")
    mean = fit.astype(np.float64).mean(axis=(0, 1))
    scale = fit.astype(np.float64).std(axis=(0, 1))
    # Reject near-constant channels rather than invent a normalization unit.
    if not np.isfinite(scale).all() or np.any(scale < 1e-6):
        raise ValueError("normal fit scale is nonfinite or too small")
    return mean, scale, calibration, len(fit)


def bridge(x, mean, scale, training_mean, training_scale):
    """Feed equivalent physical inputs through the ONNX's existing normalization."""
    value = ((x.astype(np.float64) - mean) / scale * training_scale + training_mean).astype(np.float32)
    if not np.isfinite(value).all():
        raise ValueError("adapter produced nonfinite inputs")
    return value


def run(candidate, output):
    job = candidate / "epochs-2/runs/069de2c373b7"
    card = json.loads(pinned(job / "card.json", CARD_SHA))
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", MODEL_SHA))
    training_mean, training_scale = (np.asarray(card["normalization"][k]) for k in ("mean", "scale"))
    identities = official_identities(FILES)
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="skab-target-normal-affine-v1", commit=COMMIT, files=identities,
        model_sha256=MODEL_SHA, card_sha256=CARD_SHA, sensors=SENSORS,
        fit_rows=[0, 128], calibration_rows=[128, 256], evaluation_start=256,
        minimum_windows_per_normal_partition=4, quantile=.95, scale_floor_reject=1e-6,
        fitting="population mean/std of complete contiguous fit windows only",
        candidate_count=1, training=False, service_changed=False, one_shot=True,
        gate=dict(each_experiment_false_positive_rate_max=.10, each_experiment_recall_min=.5)))
    (output / "raw").mkdir()
    results = {}
    for path, identity in identities.items():
        with urlopen(ROOT_URL + path, timeout=25) as response:
            raw = response.read(identity["size"] + 1)
        verify_blob(raw, identity["size"], identity["git_blob"])
        with (output / "raw" / Path(path).name).open("xb") as stream:
            stream.write(raw)
        try:
            mean, scale, calibration, fit_count = fit_prefix(raw)
        except ValueError as exc:
            results[path] = dict(status="ineligible", reason=str(exc), source_sha256=sha(raw))
            continue

        def scores(x):
            adapted = bridge(x, mean, scale, training_mean, training_scale)
            values, = runtime.run(None, {"windows": adapted.reshape(len(adapted), -1)})
            if values.shape != (len(x), 2) or not np.isfinite(values).all():
                raise ValueError("invalid frozen detector output")
            return values[:, 0]

        threshold = float(np.float32(np.quantile(scores(calibration), .95)))
        sidecar = output / (Path(path).stem + "-adapter.json")
        write_json(sidecar, dict(protocol_sha256=sha(protocol.read_bytes()), source_sha256=sha(raw),
            model_sha256=MODEL_SHA, fit_rows=[0, 128], calibration_rows=[128, 256],
            fit_windows=fit_count, calibration_windows=len(calibration),
            target_mean=mean.tolist(), target_scale=scale.tolist(), threshold=threshold))
        # First parse of suffix occurs after the immutable adapter record exists.
        evaluation, labels = windows(pd.read_csv(io.BytesIO(raw), sep=";").iloc[256:], True)
        report = binary_anomaly_report(scores(evaluation), labels, threshold)
        results[path] = dict(status="evaluated", adapter_sha256=sha(sidecar.read_bytes()),
            fit_windows=fit_count, calibration_windows=len(calibration), evaluation_windows=len(labels),
            threshold=threshold, report=report)
        write_json(output / (Path(path).stem + "-report.json"), results[path])
    reports = [row["report"] for row in results.values() if row["status"] == "evaluated"]
    passed = len(reports) == len(FILES) and all(r["metrics"]["false_positive_rate"] <= .10
        and r["metrics"]["recall"] >= .5 for r in reports)
    destination = output / "acceptance.json"
    write_json(destination, dict(protocol_sha256=sha(protocol.read_bytes()), experiments=results,
        aggregate=aggregate_reports(reports) if reports else None, stage_gate_passed=passed,
        production_approved=False, service_changed=False, training_performed=False,
        limitation="Tiny per-experiment normal prefixes; no unknown-equipment or stable-tail guarantee."))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("candidate", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    args = parser.parse_args()
    print(run(args.candidate, args.output))
