"""Offline adapter for owner-normalized SWaT A1 observations (no download)."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from dsnnml.training.anomaly_data import load_anomaly_dataset

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "sample_data/minimal_transformer_anomaly/production_order.local.json"
MAX_SOURCE_BYTES = 384 * 1024 * 1024
MAX_LINE = 64 * 1024


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def select_rows(path, digest, ranges, sensors):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("expected lowercase SHA-256")
    selected = {name: [] for name in ranges}
    fingerprint = hashlib.sha256()
    total = 0
    with path.open("rb") as stream:
        def records():
            nonlocal total
            while True:
                raw = stream.readline(MAX_LINE + 1)
                if not raw:
                    return
                total += len(raw)
                if len(raw) > MAX_LINE or total > MAX_SOURCE_BYTES:
                    raise ValueError("CSV exceeds source budget")
                fingerprint.update(raw)
                yield raw

        def parse(raw, encoding="utf-8"):
            return next(csv.reader([raw.decode(encoding)], strict=True))

        lines = records()
        first = next(lines, None)
        header = [] if first is None else parse(first, "utf-8-sig")
        if header != ["timestamp_s", *sensors, "label"]:
            raise ValueError("CSV columns must exactly match timestamp_s, ordered sensors, label")
        for i, raw in enumerate(lines):
            for name, (start, stop) in ranges.items():
                if start <= i < stop:
                    row = parse(raw)
                    if len(row) != len(header) or not re.fullmatch(r"[0-9]{1,12}", row[0]) or row[-1] not in {"0", "1"}:
                        raise ValueError(f"invalid timestamp, label or column count in {name}[{i}]")
                    values = [float(value) for value in row[1:-1]]
                    if any(not math.isfinite(v) or abs(v) > np.finfo(np.float32).max for v in values):
                        raise ValueError(f"invalid float32 reading in {name}[{i}]")
                    selected[name].append((int(row[0]), values, int(row[-1])))
    if fingerprint.hexdigest() != digest:
        raise ValueError("approved CSV SHA-256 mismatch")
    for name, rows in selected.items():
        start, stop = ranges[name]
        if len(rows) != stop - start or any(b[0] - a[0] != 1 for a, b in zip(rows, rows[1:])):
            raise ValueError(f"incomplete or non-contiguous one-second range: {name}")
    return selected


def prepare(normal, evaluation, plan, output):
    sensors, seq_len, ranges = plan["sensors"], plan["seq_len"], plan["ranges"]
    if (not isinstance(sensors, list) or not 1 <= len(sensors) <= 51
            or any(not isinstance(s, str) or not s.strip() or s != s.strip() or s in {"label", "timestamp_s"} for s in sensors)
            or len(set(sensors)) != len(sensors) or type(seq_len) is not int or not 2 <= seq_len <= 64):
        raise ValueError("invalid ordered sensors or window length")
    if plan["source_kind"] not in {"synthetic", "owner-normalized-swat-a1"} or set(ranges) != {"train", "calibration", "test"}:
        raise ValueError("invalid benchmark source or partitions")
    for bounds in ranges.values():
        if (not isinstance(bounds, list) or len(bounds) != 2 or any(type(v) is not int for v in bounds)
                or not 0 <= bounds[0] < bounds[1] or not 2 * seq_len <= bounds[1] - bounds[0] <= 16384
                or (bounds[1] - bounds[0]) % seq_len):
            raise ValueError("row ranges must be bounded, whole non-overlapping windows")
    if (ranges["train"][1] > ranges["calibration"][0] or normal.samefile(evaluation)
            or plan["normal_sha256"] == plan["evaluation_sha256"]):
        raise ValueError("partition ranges overlap or sources are not distinct")
    rows = select_rows(normal, plan["normal_sha256"], {k: ranges[k] for k in ("train", "calibration")}, sensors)
    rows.update(select_rows(evaluation, plan["evaluation_sha256"], {"test": ranges["test"]}, sensors))
    if not rows["train"][-1][0] < rows["calibration"][0][0] <= rows["calibration"][-1][0] < rows["test"][0][0]:
        raise ValueError("source timestamps overlap or partitions are not chronological")
    if any(row[2] for k in ("train", "calibration") for row in rows[k]):
        raise ValueError("training and calibration must contain only normal labels")
    arrays = {k + "_windows": np.asarray([r[1] for r in data], dtype=np.float32).reshape(-1, seq_len, len(sensors))
              for k, data in rows.items()}
    labels = np.asarray([r[2] for r in rows["test"]], dtype=np.int64).reshape(-1, seq_len).max(axis=1)
    if set(labels) != {0, 1}:
        raise ValueError("evaluation needs both normal and anomalous windows")
    arrays["test_labels"] = labels

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    data_path = output / "anomaly_windows.npz"
    np.savez_compressed(data_path, **arrays)
    digest = hashlib.sha256(data_path.read_bytes()).hexdigest()
    order = json.loads(SAMPLE.read_bytes())
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(sensor_variables=sensors, seq_len=seq_len)
    load_anomaly_dataset(data_path, parameters)
    order.update(name="Offline anomaly benchmark " + plan["source_kind"],
                 initialization_policy="fresh", idempotency_key="swat-adapter-" + digest[:20])
    order["data_bindings"]["detector.training_data"] = dict(
        artifact_id="swat-adapter-" + digest[:20], version="v1-" + digest[:16], kind="dataset", format="npz",
        uri=data_path.as_uri(), checksum="sha256:" + digest,
        metadata=dict(contract_id="window-anomaly-v1", synthetic=plan["source_kind"] == "synthetic"),
    )
    write_json(output / "benchmark_manifest.json", dict(
        protocol="swat-a1-normalized-window-v1", source_plan=plan, source_provenance_verified=False,
        dataset_sha256=digest, timestamp_bounds={k: [v[0][0], v[-1][0]] for k, v in rows.items()},
        window_counts={k: len(v) // seq_len for k, v in rows.items()}, test_positive_windows=int(labels.sum()),
        stride=seq_len, sampling_seconds=1, window_label="any positive row", parameters=parameters,
    ))
    request = output / "production_order.local.json"
    write_json(request, order)
    return request


def synthetic_fixture(path):
    path.mkdir(parents=True, exist_ok=False)
    sensors = ["signal_a", "signal_b", "signal_c"]
    normal, test = path / "normal.csv", path / "evaluation.csv"
    for target, count, start in ((normal, 192, 1000), (test, 64, 2000)):
        with target.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["timestamp_s", *sensors, "label"])
            for i in range(count):
                positive = int(target == test and i // 8 % 2 == 1 and i % 8 == 3)
                writer.writerow([start + i, math.sin(i / 5) + 5 * positive, math.cos(i / 7), math.sin(i / 9), positive])
    plan = dict(source_kind="synthetic", seq_len=8, sensors=sensors,
                normal_sha256=hashlib.sha256(normal.read_bytes()).hexdigest(),
                evaluation_sha256=hashlib.sha256(test.read_bytes()).hexdigest(),
                ranges={"train": [0, 128], "calibration": [128, 192], "test": [0, 64]})
    write_json(path / "plan.json", plan)
    return normal, test, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixture-dir", type=Path, help="generate mock CSVs instead of consuming owner-normalized files")
    parser.add_argument("--normal", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    if args.fixture_dir is not None and not any((args.normal, args.evaluation, args.plan)):
        normal, evaluation, plan = synthetic_fixture(args.fixture_dir)
    elif args.fixture_dir is None and all((args.normal, args.evaluation, args.plan)):
        normal, evaluation, plan = args.normal, args.evaluation, json.loads(args.plan.read_bytes())
    else:
        parser.error("provide either --fixture-dir or all of --normal --evaluation --plan")
    print(prepare(normal, evaluation, plan, args.output))


if __name__ == "__main__":
    main()
