"""Validate bounded CNN and broad-normal SKAB candidates without opening real test sets."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diagnose_frozen_benchmarks import (
    CNN_DATA,
    CNN_MODEL,
    ROOT,
    SKAB_CARD,
    SKAB_MODEL,
    paired_metrics,
    pinned,
    session,
    summarize,
)
from scripts.prepare_skab_benchmark import NORMAL, load_raw, windows
from scripts.verify_etth1_transfer import sha, write_json


def submit(output, order, binding, arrays):
    import onnx  # noqa: F401 -- native initialization order

    from scripts._smoke_http import smoke_client
    from scripts.verify_minimal_anomaly_dataset import _wait_terminal

    path = output / "candidate.npz"
    np.savez_compressed(path, **arrays)
    digest = sha(path.read_bytes())
    order["data_bindings"][binding].update(uri=path.as_uri(), checksum="sha256:" + digest,
                                        version="v1-" + digest[:16])
    order["idempotency_key"] = "benchmark-followup-" + digest[:16]
    write_json(output / "production_order.local.json", order)
    with smoke_client(output / "runs", 120., "in-process") as (api, _):
        preview = api.post("/production-orders/validate", json=order)
        if preview.status_code != 200 or not preview.json()["submission_ready"]:
            raise ValueError(preview.text)
        response = api.post("/production-orders", json=order)
        response.raise_for_status()
        job = response.json()["job_id"]
        terminal = _wait_terminal(api, job, 120.)
        if terminal["status"] != "succeeded":
            raise ValueError(f"benchmark candidate failed: {terminal.get('error')}")
        model, card = (api.get(f"/jobs/{job}/{part}") for part in ("model", "card"))
        model.raise_for_status()
        card.raise_for_status()
    return job, model.content, card.json()


def cnn(output):
    base = ROOT / "pdebench-cnn/prepared-official-20261202"
    order = json.loads((base / "production_order.local.json").read_bytes())
    order["name"] = "Darcy validation-only longer candidate"
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params.update(epochs=12)
    write_json(output / "protocol.json", dict(task="darcy-validation-followup-v1", params=params,
        data_sha256=CNN_DATA, primary="physical_rmse", secondary="physical_mae", frozen_blend_weight=.5,
        test="synthetic train-mix service auxiliary only; not used for score or selection"))
    with np.load(io.BytesIO(pinned(base / "darcy_mean_grids.npz", CNN_DATA)), allow_pickle=False) as archive:
        arrays = {split + "_" + member: archive[split + "_" + member]
                  for split in ("train", "validation") for member in ("grids", "targets")}
    for member in ("grids", "targets"):
        source = arrays["train_" + member]
        arrays["test_" + member] = .5 * (source[:8] + source[8:16])
    job, longer, _ = submit(output, order, "cnn.training_data", arrays)
    old = pinned(base / "runs/f0eec503e8c1/onnx/blackbox_step.onnx", CNN_MODEL)
    val = arrays["validation_grids"].reshape(16, -1)
    target = arrays["validation_targets"][:, 0]

    def forward(model):
        runner = session(model)
        pred, = runner.run(None, {runner.get_inputs()[0].name: val})
        if pred.shape != (16, 1) or not np.isfinite(pred).all():
            raise ValueError("invalid validation forecast")
        return pred[:, 0]

    mean = float(arrays["train_targets"].mean(dtype=np.float64))
    original = forward(old)
    results = {"train_mean": paired_metrics(np.full_like(target, mean), target),
               "frozen_cnn": paired_metrics(original, target),
               "longer_cnn": paired_metrics(forward(longer), target),
               "frozen_cnn_half_shrinkage": paired_metrics(.5 * original + .5 * mean, target)}
    winner = min(results, key=lambda k: (results[k]["rmse"], results[k]["mae"], k))
    return dict(job_id=job, new_onnx_sha256=sha(longer), metrics=results, selected=winner,
                validation_rows=len(target), independent_evaluation_used=False)


def skab(output):
    base = ROOT / "skab/prepared-official-20261202-b"
    original = base / "runs/883f4d471247"
    order = json.loads((base / "production_order.local.json").read_bytes())
    order["name"] = "SKAB broad normal validation candidate"
    rows = {"train": [0, 4608], "calibration": [4608, 6656], "probe": [6656, 9000]}
    maximum, minimum = .10, 20
    write_json(output / "protocol.json", dict(task="skab-broad-normal-v1", normal_row_ranges=rows,
        normal_probe_gate=dict(max_alarm_fraction=maximum, min_windows=minimum), training_epochs=2,
        synthetic_service_auxiliary=True, labelled_experiments_used=False))
    raw = pd.read_csv(io.BytesIO(load_raw(NORMAL, base / "raw")), sep=";")
    if len(raw) < rows["probe"][1]:
        raise ValueError("normal source does not cover the fixed ranges")

    def partition(name):
        start, stop = rows[name]
        return windows(raw.iloc[start:stop], False)[0]

    train, calibration = partition("train"), partition("calibration")
    # Synthetic shape/labels for the service's mandatory evaluation arrays. Real held-out windows
    # are absent from the order and service acceptance results are intentionally not read.
    aux = np.stack([train[:4].mean(axis=0), train[4:8].mean(axis=0),
                    train[8:12].mean(axis=0) + 1., train[12:16].mean(axis=0) + 1.])
    arrays = dict(train_windows=train, calibration_windows=calibration, test_windows=aux,
                  test_labels=np.array([0, 0, 1, 1], dtype=np.int64))
    job, model, card = submit(output, order, "detector.training_data", arrays)
    probe = partition("probe")

    def observe(data, model, threshold):
        onnx = session(model)
        result, = onnx.run(None, {"windows": data.reshape(len(data), -1)})
        if result.shape != (len(data), 2) or not np.array_equal(result[:, 1], result[:, 0] > threshold):
            raise ValueError("unexpected model output or frozen threshold")
        return summarize(result[:, 0], threshold)

    threshold = card["extra"]["calibration"]["threshold"]
    cal = observe(calibration, model, threshold)
    if not np.isclose(cal["p95"], threshold, rtol=1e-4, atol=1e-5):
        raise ValueError("new model threshold is not the calibration quantile")
    old_threshold = json.loads(pinned(original / "card.json", SKAB_CARD))["extra"]["calibration"]["threshold"]
    candidate = observe(probe, model, threshold)
    return dict(job_id=job, train_windows=len(train), new_onnx_sha256=sha(model), threshold=threshold,
                calibration=cal, old_on_probe=observe(probe, pinned(original / "onnx/blackbox_step.onnx", SKAB_MODEL), old_threshold),
                candidate_on_probe=candidate, ready_for_labelled_evaluation=(len(probe) >= minimum and
                    candidate["alarm_fraction"] <= maximum), labelled_experiments_used=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("cnn", "skab"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    report = {"cnn": cnn, "skab": skab}[args.task](directory)
    write_json(directory / "validation_report.json", report)
    print(json.dumps(report, indent=2))
