"""Prepare a pinned ETTh1 rolling one-hour forecast for the existing LSTM API."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

INPUTS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
SEQ_LEN = 24
RATIOS = (0.70, 0.15, 0.15)
RECIPE = Path(__file__).resolve().parents[1] / "configs/recipes/blackbox_lstm.yaml"


def prepare(source: Path, output: Path, *, source_sha256: str, selection_only: bool = False) -> Path:
    source, output = Path(source), Path(output).resolve()
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != source_sha256.lower():
        raise ValueError("ETTh1 source SHA-256 does not match the pinned input")
    frame = pd.read_csv(io.BytesIO(raw))
    if set(frame.columns) != {"date", *INPUTS} or len(frame.columns) != 8:
        raise ValueError("ETTh1 requires date and the seven published numeric columns")
    dates = pd.to_datetime(frame["date"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    if dates.isna().any() or not dates.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("ETTh1 timestamps must be strictly ordered, contiguous and hourly")
    values = frame[INPUTS].apply(pd.to_numeric, errors="raise").astype("float32")
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("ETTh1 input contains nonfinite float32 values")

    # Reserve one raw endpoint per split before shifting labels. The resulting
    # table boundaries still coincide with the existing loader's ratio split.
    total = len(frame) - 3
    n_train, n_val = (int(total * ratio) for ratio in RATIOS[:2])
    counts = (n_train, n_val, total - n_train - n_val)
    ratios, split_names = RATIOS, ("train", "validation", "holdout")
    protocol = "etth1-hourly-v1"
    source_end = len(frame)
    if selection_only:
        # Preserve the original training interval. Split only the original
        # validation interval into ranking and service-required auxiliary
        # intervals. Reserve an extra endpoint at their boundary.
        source_end = n_train + n_val + 2
        ranking = (n_val - 1) * 4 // 5
        counts = (n_train, ranking, n_val - 1 - ranking)
        total = sum(counts)
        # The loader truncates int(T * ratio). Offset by a quarter row to
        # preserve exact integers despite floating point round-off.
        train_ratio, val_ratio = ((count + .25) / total for count in counts[:2])
        ratios = (train_ratio, val_ratio, 1 - train_ratio - val_ratio)
        split_names = ("train", "validation", "auxiliary")
        protocol = "etth1-hourly-selection-v1"
    if min(counts) < SEQ_LEN:
        raise ValueError("ETTh1 needs at least one full window in each split")
    parts, splits = [], {}
    lo = 0
    for name, count in zip(split_names, counts):
        hi = lo + count
        part = values.iloc[lo:hi].reset_index(drop=True).copy()
        part["OT_next"] = values["OT"].iloc[lo + 1:hi + 1].to_numpy()
        parts.append(part)
        scored = count // SEQ_LEN * SEQ_LEN
        splits[name] = dict(rows=count, scored_rows=scored, windows=scored // SEQ_LEN,
                            input_start=dates.iloc[lo].isoformat(),
                            last_target=dates.iloc[hi].isoformat(),
                            last_scored_target=dates.iloc[lo + scored].isoformat())
        lo = hi + 1
    assert lo == source_end
    reference_split = "validation" if selection_only else "holdout"
    scored_part = parts[split_names.index(reference_split)].iloc[:splits[reference_split]["scored_rows"]]
    delta = scored_part["OT_next"].to_numpy(dtype="float64") - scored_part["OT"].to_numpy(dtype="float64")
    baseline = dict(rows=len(delta), mae=float(np.abs(delta).mean()), rmse=float(np.sqrt(np.square(delta).mean())))

    recipe = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))
    recipe.update(graph_id="etth1-lstm-hourly-v1", name="ETTh1 一小时滚动预测")
    recipe["nodes"][0]["parameters"].update(
        input_variables=INPUTS, output_variables=["OT_next"], seq_len=SEQ_LEN, stride=SEQ_LEN,
        hidden_dims=[16], attention_heads=1, dropout=0.0, seed=31, epochs=1, batch_size=32,
        early_stopping_patience=1, train_ratio=ratios[0], val_ratio=ratios[1], test_ratio=ratios[2],
    )
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "etth1.parquet"
    pd.concat(parts, ignore_index=True).to_parquet(dataset, index=False)
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    manifest = dict(version=protocol, source_sha256=source_sha256.lower(), raw_rows=len(frame),
                    dataset_sha256=digest, dataset_size_bytes=dataset.stat().st_size,
                    horizon_hours=1, seq_len=SEQ_LEN, stride=SEQ_LEN, splits=splits,
                    evaluation="rolling observed history, not recursive forecasting")
    manifest["persistence_" + reference_split] = baseline
    if selection_only:
        manifest.update(excluded_original_holdout_start=dates.iloc[source_end].isoformat(),
                        source_rows_available_to_orders=source_end,
                        selection_score="training.best_val_loss", selection_direction="minimize",
                        auxiliary_scoring="service-required split; never a selection input")
    binding = dict(artifact_id=protocol, version="v1-" + digest[:16], uri=dataset.as_uri(),
                   kind="dataset", format="parquet", checksum="sha256:" + digest,
                   metadata=dict(contract_id="timeseries-supervised-v1", rows=total,
                                 input_variables=INPUTS, output_variables=["OT_next"]))
    order = dict(name="ETTh1 benchmark: one-hour oil temperature", recipe_snapshot=recipe,
                 data_bindings={"network.training_data": binding}, device="cpu", initialization_policy="fresh",
                 requested_delivery_format="onnx", delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False))
    path = output / "production_order.local.json"
    for dest, value in ((output / "benchmark_manifest.json", manifest), (path, order)):
        with dest.open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--selection-only", action="store_true", help="Keep the original holdout outside the generated dataset")
    args = parser.parse_args()
    print(prepare(args.csv, args.output, source_sha256=args.sha256, selection_only=args.selection_only))


if __name__ == "__main__":
    main()
