"""Bounded ETTh1 residual candidate and SKAB normal-only calibration candidate."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diagnose_frozen_benchmarks import (
    LSTM_DATA,
    ROOT,
    SKAB_CARD,
    SKAB_MODEL,
    paired_metrics,
    pinned,
    session,
    summarize,
)
from scripts.prepare_skab_benchmark import NORMAL, load_raw, windows
from scripts.verify_etth1_transfer import INPUTS, JOB, PINS, SEQ_LEN, infer, sha, write_json


def select_etth1_candidate(metrics):
    # Baseline wins ties: a more complicated model needs a demonstrated gain.
    return min(metrics, key=lambda key: (metrics[key]["rmse"], metrics[key]["mae"], key != "persistence", key))


def lstm(output):
    import onnx  # noqa: F401 -- establish native initialization order

    from scripts._smoke_http import smoke_client
    from scripts.verify_minimal_anomaly_dataset import _wait_terminal

    base = ROOT / "etth1/prepared-selection-20261128"
    source_model = f"runs/{JOB}/onnx/blackbox_step.onnx"
    old_model = pinned(base / source_model, PINS[source_model])
    old_order = json.loads(pinned(base / f"runs/{JOB}/order.json", PINS[f"runs/{JOB}/order.json"]))
    order = json.loads((base / "production_order.local.json").read_bytes())
    order["recipe_snapshot"] = old_order["recipe_snapshot"]
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["output_variables"] = ["OT_delta"]
    write_json(output / "protocol.json", dict(protocol="etth1-validation-delta-v1", source_sha256=LSTM_DATA,
        frozen_direct_sha256=sha(old_model), parameters=parameters, ranking=["physical_rmse", "physical_mae"],
        baseline="persistence", validation_rows=[12191, 14279], auxiliary_used_for_ranking=False,
        independent_evaluation_used=False))
    source = pd.read_parquet(io.BytesIO(pinned(base / "etth1.parquet", LSTM_DATA)))
    residual = source[INPUTS].copy()
    residual["OT_delta"] = source["OT_next"] - source["OT"]
    dataset = output / "delta.parquet"
    residual.to_parquet(dataset, index=False)
    digest = sha(dataset.read_bytes())
    order.update(name="ETTh1 delta validation candidate", idempotency_key="etth1-delta-" + digest[:16])
    artifact = order["data_bindings"]["network.training_data"]
    artifact.update(uri=dataset.as_uri(), version="v1-" + digest[:16], checksum="sha256:" + digest)
    artifact["metadata"]["output_variables"] = ["OT_delta"]
    write_json(output / "production_order.local.json", order)
    with smoke_client(output / "runs", 120., "in-process") as (api, _):
        preview = api.post("/production-orders/validate", json=order)
        if preview.status_code != 200 or not preview.json()["submission_ready"]:
            raise ValueError(preview.text)
        submission = api.post("/production-orders", json=order)
        submission.raise_for_status()
        job = submission.json()["job_id"]
        terminal = _wait_terminal(api, job, 120.)
        if terminal["status"] != "succeeded":
            raise ValueError(f"ETTh1 candidate failed: {terminal.get('error')}")
        response = api.get(f"/jobs/{job}/model")
        response.raise_for_status()
        candidate = response.content
    val = source.iloc[12191:14279]
    inputs = val[INPUTS].to_numpy(dtype=np.float32).reshape(-1, SEQ_LEN, len(INPUTS))
    current, target = val["OT"].to_numpy(dtype=np.float64), val["OT_next"].to_numpy(dtype=np.float64)
    metrics = {"persistence": paired_metrics(current, target),
               "frozen_direct_lstm": paired_metrics(infer(session(old_model), inputs).ravel(), target),
               "delta_lstm": paired_metrics(current + infer(session(candidate), inputs).ravel(), target)}
    return dict(scope="validation_only", job_id=job, model_sha256=sha(candidate), dataset_sha256=digest,
                rows=len(target), metrics=metrics, selected=select_etth1_candidate(metrics),
                independent_evaluation_used=False)


def skab(output):
    base = ROOT / "skab/prepared-official-20261202-b"
    job = base / "runs/883f4d471247"
    card = json.loads(pinned(job / "card.json", SKAB_CARD))
    old = card["extra"]["calibration"]["threshold"]
    calibration, normal_probe = (1024, 4608), (4608, 6656)
    quantile, alarm_limit, minimum = .95, .10, 20
    write_json(output / "protocol.json", dict(protocol="skab-frozen-broader-calibration-v1",
        model_sha256=SKAB_MODEL, calibration=calibration, normal_probe=normal_probe, quantile=quantile,
        max_normal_probe_alarm_fraction=alarm_limit, minimum_probe_windows=minimum,
        remaining_normal_rows_reserved_from=6656, labelled_experiments_used=False))
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", SKAB_MODEL))
    raw = pd.read_csv(io.BytesIO(load_raw(NORMAL, base / "raw")), sep=";")

    def scores(interval):
        lo, hi = interval
        if len(raw) < hi:
            raise ValueError("normal file lacks the fixed scoring interval")
        x, _ = windows(raw.iloc[lo:hi], False)
        observed, = runtime.run(None, {"windows": x.reshape(len(x), -1)})
        if observed.shape != (len(x), 2) or not np.isfinite(observed).all():
            raise ValueError("unexpected anomaly score tensor")
        return observed[:, 0]

    cal = scores(calibration)
    threshold = float(np.float32(np.quantile(cal, quantile)))
    probe = scores(normal_probe)
    result = summarize(probe, threshold)
    return dict(scope="normal_only_no_onnx_or_service_threshold_change", old_threshold=old,
        threshold_candidate=threshold, calibration=summarize(cal, threshold),
        old_threshold_on_probe=summarize(probe, old), candidate_on_probe=result,
        ready_for_labelled_evaluation=(len(probe) >= minimum and result["alarm_fraction"] <= alarm_limit),
        labelled_experiments_used=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("lstm", "skab"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    data = {"lstm": lstm, "skab": skab}[args.task](target)
    write_json(target / "validation_report.json", data)
    print(json.dumps(data, indent=2))
