"""Describe already-used normal prefixes without scoring their labelled suffixes."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.diagnose_frozen_benchmarks import pinned, session, summarize
from scripts.diagnose_skab_normal_drift import coverage
from scripts.prepare_skab_benchmark import SENSORS, windows
from scripts.verify_etth1_transfer import sha, write_json
from scripts.verify_skab_new_experiments import CARD_SHA, MODEL_SHA, verify_blob

PROTOCOL_SHA = "7773907e416f512d81468c614df4b27ae337e68f5ccca3dd830c923074af54d4"
DATA_SHA = "8820ba71325c21013c7bbb9a0f88cc6dccdc4125afc60e05294abf7b88d58b5d"


def prefix_halves(raw):
    # Parse only the fixed prefix, not suffix labels. Full bytes are hashed for source identity.
    frame = pd.read_csv(io.BytesIO(raw), sep=";", nrows=256)
    if len(frame) != 256 or not frame["anomaly"].eq(0).all():
        raise ValueError("fixed prefix must contain 256 known normal rows")
    return frame, (frame.iloc[:128], frame.iloc[128:256])


def stability(first, second):
    if not len(first) or not len(second) or not all(np.isfinite(x).all() for x in (first, second)):
        raise ValueError("stability requires finite scores in both halves")
    threshold = float(np.float32(np.quantile(first, .95)))
    return dict(first_half_windows=len(first), second_half_windows=len(second),
        first_half_p95=threshold, second_half_p95=float(np.quantile(second, .95)),
        later_half_at_first_threshold=summarize(second, threshold),
        first_half_median=float(np.median(first)), second_half_median=float(np.median(second)),
        observed_max_window_weight_first=1. / len(first))


def run(candidate, prior, output):
    protocol = json.loads(pinned(prior / "protocol.json", PROTOCOL_SHA))
    job = candidate / "epochs-2/runs/069de2c373b7"
    card = json.loads(pinned(job / "card.json", CARD_SHA))
    with np.load(io.BytesIO(pinned(candidate / "epochs-2/candidate.npz", DATA_SHA)), allow_pickle=False) as archive:
        train = archive["train_windows"]
    mean, scale = (np.asarray(card["normalization"][k], dtype=np.float64) for k in ("mean", "scale"))
    np.testing.assert_allclose(mean, train.astype(np.float64).mean(axis=(0, 1)), rtol=1e-6, atol=1e-6)
    expected = train.astype(np.float64).std(axis=(0, 1))
    np.testing.assert_allclose(scale, np.where(expected < 1e-6, 1., expected), rtol=1e-6, atol=1e-6)
    runtime = session(pinned(job / "onnx/blackbox_step.onnx", MODEL_SHA))
    output.mkdir(parents=True, exist_ok=False)
    new_protocol = output / "protocol.json"
    write_json(new_protocol, dict(protocol="skab-prefix-stability-only-v1", model_sha256=MODEL_SHA,
        prior_protocol_sha256=PROTOCOL_SHA, raw_prefix=[0, 256], halves=[[0, 128], [128, 256]],
        no_suffix_parsed=True, first_half_threshold_diagnostic_only=True, model_threshold_changed=False))
    results = {}
    for name, identity in protocol["files"].items():
        raw = (prior / "raw" / Path(name).name).read_bytes()
        verify_blob(raw, identity["size"], identity["git_blob"])
        frame, halves = prefix_halves(raw)
        scores = []
        for half in halves:
            x, _ = windows(half, True)
            observed, = runtime.run(None, {"windows": x.reshape(len(x), -1)})
            if observed.shape != (len(x), 2) or not np.isfinite(observed).all():
                raise ValueError("invalid frozen model scores")
            scores.append(observed[:, 0])
        full, _ = windows(frame, True)
        sensors = [dict(sensor=s, **row) for s, row in zip(SENSORS, coverage(train, full, mean, scale))]
        results[name] = dict(**stability(*scores), sensors=sensors, source_sha256=sha(raw))
    result = output / "diagnostic.json"
    write_json(result, dict(protocol_sha256=sha(new_protocol.read_bytes()), normalization_matches_training=True,
        experiments=results, scope="previously_used_normal_prefixes_only_not_acceptance",
        suffix_scored=False, deployed_threshold_changed=False,
        limitation="Input drift statistics are not per-sensor reconstruction-error contributions."))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.candidate, args.prior, args.output))
