"""Read-only LSTM alignment and SKAB calibration coverage probes."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.prepare_skab_benchmark import NORMAL, load_raw, windows
from scripts.verify_etth1_transfer import INPUTS, JOB, PINS, SEQ_LEN, infer, sha, write_json

ROOT = Path(__file__).resolve().parents[1] / "benchmark"
LSTM_DATA = "e9e2db3019daadfb1d424552fc916ac671d5344c8bbd74c26c97606b4ca2b9e8"
ETTH1_RAW = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
SKAB_MODEL = "01b0e181f2c2c64dbd1fdda9bb2001c33d4fee11201b1ffe0db8db41bb38cd99"
SKAB_CARD = "7430d173f360f7aef0f5a3da091c244881ddc4554b12f65f6a9e578724dba6b5"
SKAB_DATA = "dc763117a1d473a731fa96afd99ffffa0f34404a40ad34a5981da6b54edfc0b2"
CNN_MODEL = "88806a42e1c835193d2c6906a4ee5924b0c9b6c39283f7966297643e96549b03"
CNN_DATA = "f57d3209f50462aba7e50f4be8195b9cd4809b03cc4a183c8105f54a9c22e55f"


def pinned(path, expected):
    payload = path.read_bytes()
    if sha(payload) != expected:
        raise ValueError(f"benchmark artifact changed: {path.name}")
    return payload


def session(model):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def paired_metrics(predicted, observed):
    error = predicted.astype(np.float64) - observed
    return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                bias=float(error.mean()))


def delta_ridge(train, validation):
    """An inexpensive residual-target probe, not an LSTM retraining result."""
    x = train[:, :-1].astype(np.float64)
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.
    x = np.column_stack((np.ones(len(x)), (x - mu) / scale))
    y = train[:, -1].astype(np.float64) - train[:, -2]
    penalty = np.diag([0., *([1.] * (x.shape[1] - 1))])
    weights = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    val = np.column_stack((np.ones(len(validation)), (validation[:, :-1] - mu) / scale))
    return validation[:, -2] + val @ weights


def lstm():
    from onnx import load_from_string, numpy_helper

    base = ROOT / "etth1/prepared-selection-20261128"
    model_path = f"runs/{JOB}/onnx/blackbox_step.onnx"
    model = pinned(base / model_path, PINS[model_path])
    tab = pd.read_parquet(io.BytesIO(pinned(base / "etth1.parquet", LSTM_DATA))).iloc[:14279]
    cols = [*INPUTS, "OT_next"]
    block = tab[cols].to_numpy(dtype=np.float32)
    raw = pinned(ROOT / "etth1/raw/ETTh1.csv", ETTH1_RAW)
    raw = pd.read_csv(io.BytesIO(raw), nrows=14281)[INPUTS].to_numpy(dtype=np.float32)
    # The two endpoints reserved by preparation do not move into another split.
    for table, original in ((block[:12191], raw[:12192]), (block[12191:], raw[12192:14281])):
        np.testing.assert_array_equal(table[:, :-1], original[:-1])
        np.testing.assert_array_equal(table[:, -1], original[1:, -1])
    val = block[12191:]
    train = block[:12168].astype(np.float64)
    buffers = {v.name: numpy_helper.to_array(v) for v in load_from_string(model).graph.initializer}
    for name, rows in (("input", train[:, :-1]), ("output", train[:, -1:])):
        np.testing.assert_allclose(buffers[name + "_mean"], rows.mean(axis=0), rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(buffers[name + "_std"], rows.std(axis=0, ddof=1).clip(1e-8), rtol=1e-5, atol=1e-6)
    inputs = val[:, :-1].reshape(-1, SEQ_LEN, len(INPUTS))
    runtime = session(model)
    pred = infer(runtime, inputs)
    np.testing.assert_allclose(infer(runtime, inputs[:1]), pred[:1], atol=1e-5, rtol=1e-5)
    y = val[:, -1]
    return dict(scope="ETTh1_validation_only", validation_points=len(val), onnx_sha256=PINS[model_path],
        training_and_validation_target_alignment="exact", per_window_zero_state_and_carry_checked=True,
        embedded_normalization_matches_training_windows=True,
        metrics={"frozen_lstm": paired_metrics(pred.ravel(), y), "persistence": paired_metrics(val[:, -2], y),
                 "train_only_delta_ridge": paired_metrics(delta_ridge(block[:12168], val), y)},
        independent_evaluation_used=False, normalization_refit_for_lstm=False, trained_lstm=False)


def summarize(scores, threshold):
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("invalid benchmark reconstruction scores")
    alarms = int(np.sum(scores > threshold))
    return dict(windows=len(scores), alarm_count=alarms, alarm_fraction=alarms / len(scores),
                median=float(np.median(scores)), p95=float(np.quantile(scores, .95)))


def skab():
    base = ROOT / "skab/prepared-official-20261202-b"
    job = base / "runs/883f4d471247"
    card = json.loads(pinned(job / "card.json", SKAB_CARD))
    threshold = card["extra"]["calibration"]["threshold"]
    with np.load(io.BytesIO(pinned(base / "skab_windows.npz", SKAB_DATA)), allow_pickle=False) as archive:
        calibration = archive["calibration_windows"]
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", SKAB_MODEL))

    def observe(data):
        result, = runtime.run(None, {"windows": data.reshape(len(data), -1)})
        if result.shape != (len(data), 2) or not np.array_equal(result[:, 1], result[:, 0] > threshold):
            raise ValueError("ONNX alarm does not match frozen threshold")
        return summarize(result[:, 0], threshold)

    normal = pd.read_csv(io.BytesIO(load_raw(NORMAL, base / "raw")), sep=";")
    ranges = [(1536, 3072), (3072, 4608)]
    probes = [dict(row_range=[lo, hi], **observe(windows(normal.iloc[lo:hi], False)[0])) for lo, hi in ranges]
    return dict(scope="normal_file_only_same_record_later_time_blocks", threshold=threshold,
        onnx_sha256=SKAB_MODEL, original_calibration=observe(calibration), normal_probes=probes,
        test_experiments_used=False, threshold_changed=False)


def cnn():
    base = ROOT / "pdebench-cnn/prepared-official-20261202"
    with np.load(io.BytesIO(pinned(base / "darcy_mean_grids.npz", CNN_DATA)), allow_pickle=False) as archive:
        train = archive["train_targets"][:, 0].astype(np.float64)
        y = archive["validation_targets"][:, 0].astype(np.float64)
        x = archive["validation_grids"]
    model = session(pinned(base / "runs/f0eec503e8c1/onnx/blackbox_step.onnx", CNN_MODEL))
    prediction, = model.run(None, {model.get_inputs()[0].name: x.reshape(len(x), -1)})
    if prediction.shape != (len(y), 1) or not np.isfinite(prediction).all():
        raise ValueError("unexpected frozen CNN output")
    baseline = np.full_like(y, train.mean())

    def summary(values):
        squared = np.square(values - y)
        top = np.argsort(-squared, kind="stable")[:3]
        return dict(**paired_metrics(values, y), max_abs_error=float(np.sqrt(squared[top[0]])),
                    top3_share_of_squared_error=float(squared[top].sum() / squared.sum()) if squared.sum() else 0.,
                    top3_source_rows=(top + 64).tolist())

    return dict(scope="pdebench_darcy_validation_only", onnx_sha256=CNN_MODEL, validation_rows=len(y),
                cnn=summary(prediction[:, 0]), train_mean=summary(baseline), test_used=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("lstm", "skab", "cnn"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"lstm": lstm, "skab": skab, "cnn": cnn}[args.task]()
    write_json(args.output / "diagnostic.json", report)
    print(json.dumps(report, indent=2))
