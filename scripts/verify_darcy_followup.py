"""Score the frozen Darcy CNN winner on a new pinned official row range."""

import argparse
import io
import json
from pathlib import Path

import numpy as np

from scripts.diagnose_frozen_benchmarks import (
    CNN_DATA,
    CNN_MODEL,
    ROOT,
    paired_metrics,
    pinned,
    session,
)
from scripts.prepare_pdebench_cnn import (
    OFFICIAL_URL,
    OfficialRangeReader,
    extract_hdf5,
    grid_and_mean,
)
from scripts.verify_etth1_transfer import sha, write_json

JOB = "b231b970288f"
WINNER = "aee9e3090ac46d14a77d8e3b6265e5e86aaabd28b6b58bd7f784641db16bd661"
SELECTION = "a9f8bb646668e0fd99e828f79a89dec0f752ed28205b42b426d44994a5679b5e"
SOURCE = "603473f6df16526ce844ea777c68aea6f4d946ef9f65c29a1faeba3cfdb5ba72"
START, STOP = 256, 320


def forecast(model, grids):
    runtime = session(model)
    name = runtime.get_inputs()[0].name
    flat = grids.reshape(len(grids), -1)
    values, = runtime.run(None, {name: flat})
    if values.shape != (len(grids), 1) or not np.isfinite(values).all():
        raise ValueError("unexpected CNN independent-evaluation outputs")
    single, = runtime.run(None, {name: flat[:1]})
    np.testing.assert_allclose(single, values[:1], rtol=1e-5, atol=1e-5)
    return values[:, 0]


def run(output):
    root = ROOT / "pdebench-cnn"
    base = root / "prepared-official-20261202"
    candidate = root / "prepared-followup-20261202-b"
    report = json.loads(pinned(candidate / "validation_report.json", SELECTION))
    if report["selected"] != "longer_cnn" or report["job_id"] != JOB or report["new_onnx_sha256"] != WINNER:
        raise ValueError("frozen validation decision changed")
    model = pinned(candidate / f"runs/{JOB}/onnx/blackbox_step.onnx", WINNER)
    old = pinned(base / "runs/f0eec503e8c1/onnx/blackbox_step.onnx", CNN_MODEL)
    source = json.loads(pinned(base / "benchmark_manifest.json", SOURCE))["source"]
    with np.load(io.BytesIO(pinned(base / "darcy_mean_grids.npz", CNN_DATA)), allow_pickle=False) as archive:
        baseline = float(archive["train_targets"].mean(dtype=np.float64))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="darcy-frozen-cnn-independent-v1", official_url=OFFICIAL_URL,
        etag=source["etag"], object_bytes=source["object_bytes"], rows=[START, STOP], previously_used_rows=[0, 96],
        onnx_sha256=WINNER, validation_report_sha256=SELECTION, original_onnx_sha256=CNN_MODEL,
        baseline_train_mean=baseline, primary_metric="rmse", secondary_metric="mae",
        training_or_model_selection=False, official_leaderboard_protocol=False, dense_field_prediction=False))

    with OfficialRangeReader() as response:
        if response.etag != source["etag"] or response.size != source["object_bytes"]:
            raise ValueError("official Darcy object does not match the frozen training origin")
        coefficient, solution = extract_hdf5(response, start=START, stop=STOP)
        acquired = response.downloaded
    grid, values = grid_and_mean(coefficient, solution, STOP - START)
    data = output / "independent_grids.npz"
    np.savez_compressed(data, grids=grid, targets=values)
    observed = values[:, 0].astype(np.float64)
    metrics = {"selected_cnn": paired_metrics(forecast(model, grid), observed),
               "original_cnn": paired_metrics(forecast(old, grid), observed),
               "train_mean": paired_metrics(np.full_like(observed, baseline), observed)}
    destination = output / "acceptance.json"
    write_json(destination, dict(protocol_sha256=sha(protocol.read_bytes()), evaluation_npz_sha256=sha(data.read_bytes()),
        job_id=JOB, onnx_sha256=WINNER, rows=len(observed), source_bytes_downloaded=acquired,
        scores=metrics, scope="official_source_independent_rows_scalar_benchmark_not_leaderboard"))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.output))
