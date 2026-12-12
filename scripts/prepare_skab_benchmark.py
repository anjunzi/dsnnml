"""Adapt an immutable SKAB subset to window-anomaly-v1 without refitting the service contract."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

COMMIT = "b2c0d46c2971dcbfe71e26087b6d231998bb91c2"
ROOT_URL = f"https://raw.githubusercontent.com/waico/SKAB/{COMMIT}/"
NORMAL = "data/anomaly-free/anomaly-free.csv"
FILES = {NORMAL: (814703, "cbad1cdbe8c64db96e4a750c89af327224987469"),
         "data/valve1/0.csv": (110346, "2ce187800cfc29a3fc533250b62149f68f55c0ee"),
         "data/valve1/1.csv": (110330, "d4ce8f6ed422f22efb2c2679f735fc3dd5ea60c5"),
         "data/valve1/2.csv": (103507, "70e2f50cbe6463c4dfcc95c6f6d40d67be94e7e5")}
SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure", "Temperature",
           "Thermocouple", "Voltage", "Volume Flow RateRMS"]
SEQ = 16
NORMAL_RANGES = {"train": [0, 1024], "calibration": [1024, 1536]}
RECIPE = Path(__file__).resolve().parents[1] / "sample_data/minimal_transformer_anomaly/production_order.local.json"


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def load_raw(path, root):
    size, blob = FILES[path]
    source = urlopen(ROOT_URL + path, timeout=25) if root is None else (root / path).open("rb")
    with source as stream:
        raw = stream.read(size + 1)
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    if len(raw) != size or actual != blob:
        raise ValueError(f"SKAB source changed: {path}")
    return raw


def windows(frame, labelled):
    expected = {"datetime", *SENSORS} | ({"anomaly", "changepoint"} if labelled else set())
    if len(frame.columns) != len(expected) or set(frame.columns) != expected:
        raise ValueError("unexpected SKAB sensor or label columns")
    time = pd.to_datetime(frame["datetime"], errors="raise")
    steps = time.diff().iloc[1:]
    if time.isna().any() or not steps.gt(pd.Timedelta(0)).all():
        raise ValueError("SKAB timestamps must increase within an experiment")
    values = frame[SENSORS].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite SKAB readings")
    labels = frame["anomaly"].to_numpy() if labelled else np.zeros(len(frame), dtype=np.int64)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("invalid binary SKAB point labels")
    # Every window is wholly within one experiment or normal partition and one continuous 1 Hz segment.
    cut = np.flatnonzero(steps.ne(pd.Timedelta(seconds=1)).to_numpy()) + 1
    bounds = [0, *cut.tolist(), len(frame)]
    starts = [i for lo, hi in zip(bounds, bounds[1:]) for i in range(lo, hi - SEQ + 1, SEQ)]
    if not starts:
        raise ValueError("SKAB partition contains no full contiguous window")
    return (np.stack([values[i:i + SEQ] for i in starts]),
            np.asarray([labels[i:i + SEQ].max() for i in starts], dtype=np.int64))


def prepare(output, source_root=None):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "protocol.json", dict(protocol="skab-transformer-window-v1", commit=COMMIT,
        sources=FILES, sensors=SENSORS, seq_len=SEQ, stride=SEQ, normal_ranges=NORMAL_RANGES,
        test_files=[p for p in FILES if p != NORMAL], threshold_quantile=.95, epochs=2,
        uses_test_for_selection=False, official_leaderboard_protocol=False))
    raw_files = {}
    frames = {}
    for path in FILES:
        raw = load_raw(path, source_root)
        raw_path = output / "raw" / path
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with raw_path.open("xb") as stream:
            stream.write(raw)
        raw_files[path] = hashlib.sha256(raw).hexdigest()
        frames[path] = pd.read_csv(io.BytesIO(raw), sep=";")
    normal = frames.pop(NORMAL)
    if len(normal) < max(stop for _, stop in NORMAL_RANGES.values()):
        raise ValueError("normal file does not cover the preregistered ranges")
    arrays = {name + "_windows": windows(normal.iloc[start:stop], False)[0]
              for name, (start, stop) in NORMAL_RANGES.items()}
    test = {name: windows(frame, True) for name, frame in frames.items()}
    arrays["test_windows"] = np.concatenate([x for x, _ in test.values()])
    arrays["test_labels"] = np.concatenate([y for _, y in test.values()])
    if set(arrays["test_labels"]) != {0, 1}:
        raise ValueError("evaluation requires both labelled classes")
    data = output / "skab_windows.npz"
    np.savez_compressed(data, **arrays)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    order = json.loads(RECIPE.read_bytes())
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params.update(sensor_variables=SENSORS, seq_len=SEQ, epochs=2, threshold_quantile=.95)
    order.update(name="SKAB eight-sensor Transformer benchmark", initialization_policy="fresh",
                 idempotency_key="skab-window-" + digest[:16])
    order["data_bindings"]["detector.training_data"] = dict(artifact_id="skab-window-v1", uri=data.as_uri(),
        kind="dataset", format="npz", checksum="sha256:" + digest, version="v1-" + digest[:16],
        metadata=dict(contract_id="window-anomaly-v1", synthetic=False))
    write_json(output / "benchmark_manifest.json", dict(raw_sha256=raw_files, dataset_sha256=digest,
        windows={k: len(v) for k, v in arrays.items() if k.endswith("_windows")},
        experiments={k: dict(windows=len(y), positive=int(y.sum())) for k, (_, y) in test.items()},
        window_label="any positive anomaly row; changepoint is not used for scoring"))
    request = output / "production_order.local.json"
    write_json(request, order)
    return request


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-root", type=Path, help="optional local copy of the pinned official repository files")
    args = parser.parse_args()
    print(prepare(args.output, args.source_root))
