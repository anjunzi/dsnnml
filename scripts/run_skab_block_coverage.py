"""Normal-only, seen-record development experiment; never independent acceptance."""

import argparse
import io
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diagnose_frozen_benchmarks import session, summarize
from scripts.prepare_skab_benchmark import NORMAL, SEQ, load_raw, windows
from scripts.run_benchmark_followup import submit
from scripts.verify_etth1_transfer import sha, write_json

BLOCK, STOP, BUDGETS = 128, 8960, (2, 6)
OFFSETS = {"train": (0, 64), "calibration": (64, 96), "validation": (96, 128)}


def split_windows(frame):
    if len(frame) < STOP:
        raise ValueError("normal record lacks fixed block coverage")
    collected = {key: [] for key in OFFSETS}
    ids = {key: [] for key in OFFSETS}
    time = pd.to_datetime(frame["datetime"], errors="raise")
    if time.isna().any() or not time.diff().iloc[1:].gt(pd.Timedelta(0)).all():
        raise ValueError("normal record timestamps must be strictly increasing")
    for block in range(0, STOP, BLOCK):
        for name, (lo, hi) in OFFSETS.items():
            start, end = block + lo, block + hi
            section = frame.iloc[start:end]
            gaps = np.flatnonzero(time.iloc[start:end].diff().iloc[1:].ne(pd.Timedelta(seconds=1)).to_numpy()) + 1
            bounds = [0, *gaps.tolist(), len(section)]
            # Explicit source-row identities are retained, not just sampled array counts.
            starts = [i for a, b in zip(bounds, bounds[1:]) for i in range(a, b - SEQ + 1, SEQ)]
            if starts:
                values, _ = windows(section, False)
                if len(values) != len(starts):
                    raise ValueError("window builder and recorded source row identities disagree")
                collected[name].append(values)
                ids[name].extend([[start + i, start + i + SEQ] for i in starts])
    if any(not parts for parts in collected.values()):
        raise ValueError("normal coverage must contain all three partitions")
    return {key: np.concatenate(parts) for key, parts in collected.items()}, ids


def run(root, output):
    import onnx  # noqa: F401 -- native initialization order

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="skab-seen-normal-block-development-v1", block_rows=BLOCK,
        source_range=[0, STOP], offsets=OFFSETS, budgets=BUDGETS, score="development normal alarm fraction",
        threshold_quantile=.95, seed=42, labelled_experiments_used=False,
        independent_acceptance=False, adjacent_correlated_partitions=True,
        no_anomaly_discrimination_evidence=True))
    base = root / "prepared-official-20261202-b"
    raw = load_raw(NORMAL, base / "raw")
    data, identities = split_windows(pd.read_csv(io.BytesIO(raw), sep=";"))
    write_json(output / "split_rows.json", identities)
    base_order = json.loads((base / "production_order.local.json").read_bytes())
    training = data["train"]
    aux = np.stack([training[:4].mean(axis=0), training[4:8].mean(axis=0),
                    training[8:12].mean(axis=0) + 1., training[12:16].mean(axis=0) + 1.])
    arrays = dict(train_windows=training, calibration_windows=data["calibration"],
                  test_windows=aux, test_labels=np.array([0, 0, 1, 1], dtype=np.int64))
    results = {}
    for epochs in BUDGETS:
        directory = output / f"epochs-{epochs}"
        directory.mkdir(exist_ok=False)
        order = deepcopy(base_order)
        order["name"] = f"SKAB block coverage {epochs} epochs"
        order["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = epochs
        job, model, card = submit(directory, order, "detector.training_data", arrays)
        threshold = card["extra"]["calibration"]["threshold"]
        runtime = session(model)
        observed = {}
        for partition in ("calibration", "validation"):
            values = data[partition]
            result, = runtime.run(None, {"windows": values.reshape(len(values), -1)})
            if result.shape != (len(values), 2) or not np.array_equal(result[:, 1], result[:, 0] > threshold):
                raise ValueError("model decisions do not match frozen candidate threshold")
            observed[partition] = summarize(result[:, 0], threshold)
        if not np.isclose(observed["calibration"]["p95"], threshold, atol=1e-5, rtol=1e-4):
            raise ValueError("calibration quantile mismatch")
        results[str(epochs)] = dict(job_id=job, onnx_sha256=sha(model), threshold=threshold, partitions=observed)
    selected = min(results, key=lambda key: (results[key]["partitions"]["validation"]["alarm_fraction"], int(key)))
    path = output / "development_report.json"
    write_json(path, dict(protocol_sha256=sha(protocol.read_bytes()), normal_source_sha256=sha(raw),
        split_rows_sha256=sha((output / "split_rows.json").read_bytes()),
        counts={key: len(value) for key, value in data.items()}, candidates=results, selected_development_budget=int(selected),
        independent_acceptance=False, alarm_only_selection_not_detection_quality=True,
        labelled_experiments_used=False, production_approved=False))
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.root, args.output))
