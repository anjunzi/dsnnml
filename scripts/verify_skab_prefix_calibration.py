"""Explicit target-normal-prefix calibration, distinct from zero-adaptation transfer."""

import argparse
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from dsnnml.training.anomaly_metrics import binary_anomaly_report
from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.prepare_skab_benchmark import COMMIT, ROOT_URL, windows
from scripts.verify_etth1_transfer import sha, write_json
from scripts.verify_skab_new_experiments import (
    CARD_SHA,
    MODEL_SHA,
    official_identities,
    verify_blob,
)

FILES = [f"data/valve1/{index}.csv" for index in (6, 7, 8)]
PREFIX, QUANTILE, MIN_WINDOWS = 256, .95, 4


def partition(frame):
    if len(frame) <= PREFIX or not frame.iloc[:PREFIX]["anomaly"].eq(0).all():
        raise ValueError("fixed prefix is not fully labelled normal; do not shorten it using attack labels")
    prefix, _ = windows(frame.iloc[:PREFIX], True)
    if len(prefix) < MIN_WINDOWS:
        raise ValueError("normal prefix has too few contiguous calibration windows")
    later, labels = windows(frame.iloc[PREFIX:], True)
    if set(labels) != {0, 1}:
        raise ValueError("post-prefix evaluation requires normal and anomalous windows")
    return prefix, later, labels


def aggregate_reports(reports):
    counts = {key: sum(report["confusion_matrix"][key] for report in reports)
              for key in ("true_positive", "false_positive", "true_negative", "false_negative")}
    tp, fp, tn, fn = (counts[key] for key in ("true_positive", "false_positive", "true_negative", "false_negative"))
    precision = tp / (tp + fp) if tp + fp else 0.
    recall = tp / (tp + fn)
    return dict(confusion_matrix=counts, precision=precision, recall=recall, false_positive_rate=fp / (fp + tn),
                f1=2 * precision * recall / (precision + recall) if precision + recall else 0.)


def run(candidate, output):
    job = candidate / "epochs-2/runs/069de2c373b7"
    card = json.loads(pinned(job / "card.json", CARD_SHA))
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", MODEL_SHA))
    old = card["extra"]["calibration"]["threshold"]
    output.mkdir(parents=True, exist_ok=False)
    identities = official_identities(FILES)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="skab-target-normal-prefix-v1", commit=COMMIT, files=identities,
        model_sha256=MODEL_SHA, prefix_source_rows=[0, PREFIX], prefix_all_normal_required=True,
        min_calibration_windows=MIN_WINDOWS, quantile=QUANTILE, flag="score > experimental_threshold",
        embedded_threshold_changed=False, old_threshold=old, threshold_sidecar_only=True,
        normal_alarm_limit=.10, required_recall=.5, post_prefix_evaluation=True, train=False))
    (output / "raw").mkdir()
    results = {}
    for path, identity in identities.items():
        with urlopen(ROOT_URL + path, timeout=25) as response:
            raw = response.read(identity["size"] + 1)
        verify_blob(raw, identity["size"], identity["git_blob"])
        with (output / "raw" / Path(path).name).open("xb") as stream:
            stream.write(raw)
        frame = pd.read_csv(io.BytesIO(raw), sep=";")
        try:
            normal, evaluation, labels = partition(frame)
        except ValueError as exc:
            results[path] = dict(status="ineligible", reason=str(exc), source_sha256=sha(raw))
            continue

        def scores(x):
            values, = runtime.run(None, {"windows": x.reshape(len(x), -1)})
            if (values.shape != (len(x), 2) or not np.isfinite(values).all()
                    or not np.array_equal(values[:, 1], values[:, 0] > old)):
                raise ValueError("model output does not match its frozen contract")
            return values[:, 0]

        threshold = float(np.float32(np.quantile(scores(normal), QUANTILE)))
        # Persist target-specific threshold before evaluation inference, never overwrite the ONNX flag.
        write_json(output / (Path(path).stem + "-calibration.json"), dict(model_sha256=MODEL_SHA,
            source_sha256=sha(raw), prefix=[0, PREFIX], windows=len(normal), threshold=threshold))
        values = scores(evaluation)
        results[path] = dict(status="evaluated", source_sha256=sha(raw), calibration_windows=len(normal),
            evaluation_windows=len(labels), threshold=threshold,
            calibrated=binary_anomaly_report(values, labels, threshold),
            unadapted_same_rows=binary_anomaly_report(values, labels, old))
        write_json(output / (Path(path).stem + "-report.json"), results[path])
    eligible = [row for row in results.values() if row["status"] == "evaluated"]
    passed = len(eligible) == len(FILES) and all(row["calibrated"]["metrics"]["false_positive_rate"] <= .10
                and row["calibrated"]["metrics"]["recall"] >= .5 for row in eligible)
    destination = output / "acceptance.json"
    write_json(destination, dict(protocol_sha256=sha(protocol.read_bytes()), experiments=results,
        aggregate_calibrated=aggregate_reports([row["calibrated"] for row in eligible]) if eligible else None,
        all_experiments_eligible=len(eligible) == len(FILES), stage_gate_passed=passed,
        embedded_threshold_changed=False, service_api_changed=False, production_approved=False))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.candidate, args.output))
