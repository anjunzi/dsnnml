"""Score the pinned ETTh1 winner on a previously unused official ETTh2 interval."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

from scripts.prepare_etth1_benchmark import INPUTS, SEQ_LEN

COMMIT = "11ab373cf9c9f5be7698e219a5a170e1b1c8a930"
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/" + COMMIT + "/ETT-small/ETTh2.csv"
BLOB = "6e3760778598fdee5208213d3fce122637307eec"
SOURCE_BYTES = 2417960
START, END = "2018-04-01T00:00:00", "2018-06-01T00:00:00"
JOB = "d30e4f4b48fd"
PINS = {"selection_report.json": "14bb659bc78bf7f48ba18b0583a4ff169c0b0e6f19fd81b674a5dd5fb572b67a",
        f"runs/{JOB}/order.json": "2ace6572141ad811b63a9cd7e5bea12a05471167c75dc723e2a63f453eeb7be2",
        f"runs/{JOB}/onnx/blackbox_step.onnx": "b0dd7e46d03adc91db4fd1be0942590b60e82e6e6e9f93b8d646d605653bcf21"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_source(raw):
    git_object = f"blob {len(raw)}\0".encode("ascii") + raw
    if len(raw) != SOURCE_BYTES or hashlib.sha1(git_object).hexdigest() != BLOB:
        raise ValueError("ETTh2 bytes do not match the approved upstream Git blob")


def extract(raw, start, end):
    frame = pd.read_csv(io.BytesIO(raw))
    if list(frame.columns) != ["date", *INPUTS]:
        raise ValueError("ETTh2 input order does not match the frozen ETTh1 model")
    ts = pd.to_datetime(frame["date"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    if ts.isna().any() or not ts.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all():
        raise ValueError("ETTh2 timestamps must be contiguous and hourly")
    times = pd.date_range(start, end, freq="h")
    if len(times) <= 1 or (len(times) - 1) % SEQ_LEN or times[-1] != pd.Timestamp(end):
        raise ValueError("evaluation interval requires complete windows and the final label endpoint")
    selected = frame.loc[ts.between(times[0], times[-1]), INPUTS]
    if len(times) != len(selected):
        raise ValueError("evaluation interval requires complete windows and the final label endpoint")
    values = selected.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite ETTh2 evaluation input")
    return values[:-1].reshape(-1, SEQ_LEN, len(INPUTS)), values[1:, -1].reshape(-1, SEQ_LEN)


def infer(session, windows):
    if [node.name for node in session.get_inputs()] != ["x_t", "h_0", "c_0"]:
        raise ValueError("unexpected frozen ONNX input names")
    states = [np.zeros((1, len(windows), 16), dtype=np.float32) for _ in range(2)]
    outputs = []
    for step in range(SEQ_LEN):
        y, h, c = session.run(["y_t", "h_0_new", "c_0_new"],
            {"x_t": windows[:, step, :].copy(), "h_0": states[0], "c_0": states[1]})
        if (y.shape != (len(windows), 1) or h.shape != states[0].shape or c.shape != states[1].shape
                or not all(np.isfinite(a).all() for a in (y, h, c))):
            raise ValueError("invalid ONNX forecast/state shape or values")
        states = [h, c]
        outputs.append(y[:, 0])
    return np.stack(outputs, axis=1)


def run(selection, output, local_source=None):
    import onnxruntime as ort

    frozen = {}
    for path, digest in PINS.items():
        frozen[path] = (selection / path).read_bytes()
        if sha(frozen[path]) != digest:
            raise ValueError(f"frozen ETTh1 artifact changed: {path}")
    params = json.loads(frozen[f"runs/{JOB}/order.json"])["recipe_snapshot"]["nodes"][0]["parameters"]
    if (params["input_variables"] != INPUTS or params["output_variables"] != ["OT_next"]
            or params["seq_len"] != SEQ_LEN or params["stride"] != SEQ_LEN):
        raise ValueError("frozen recipe does not match the transfer protocol")
    output.mkdir(parents=True, exist_ok=False)
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="etth1-to-etth2-hourly-v1", frozen_artifacts=PINS, model_job=JOB,
        upstream_url=URL, upstream_git_blob=BLOB, evaluation_source="official_ETTh2_other_station",
        input_start=START, input_end_exclusive=END, final_target_endpoint=END, seq_len=SEQ_LEN,
        history="observed inputs with zero h/c per nonoverlapping window", baseline="OT(t)",
        training_or_refit=False, used_for_selection=False, original_etth1_holdout_used=False))

    if local_source is None:
        try:
            with urlopen(URL, timeout=25) as stream:
                raw = stream.read(SOURCE_BYTES + 1)
        except OSError:
            raise RuntimeError("could not retrieve the pinned official ETTh2 file") from None
    else:
        with local_source.open("rb") as stream:
            raw = stream.read(SOURCE_BYTES + 1)
    check_source(raw)
    with (output / "ETTh2.csv").open("xb") as stream:
        stream.write(raw)
    windows, actual = extract(raw, START, END)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(frozen[f"runs/{JOB}/onnx/blackbox_step.onnx"], sess_options=options,
                                   providers=["CPUExecutionProvider"])
    prediction = infer(session, windows)
    np.testing.assert_allclose(prediction[:1], infer(session, windows[:1]), rtol=1e-5, atol=1e-5)

    def metrics(values):
        error = values.astype(np.float64) - actual
        return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())))

    destination = output / "acceptance.json"
    write_json(destination, dict(protocol_sha256=sha(protocol.read_bytes()), source_sha256=sha(raw),
        onnx_sha256=PINS[f"runs/{JOB}/onnx/blackbox_step.onnx"], job_id=JOB,
        windows=len(windows), paired_points=actual.size,
        first_target=(pd.Timestamp(START) + pd.Timedelta(hours=1)).isoformat(), last_target=END,
        lstm=metrics(prediction), persistence=metrics(windows[:, :, -1]),
        scope="cross_station_transfer_only_not_etth1_same_station_holdout"))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv", type=Path, help="use the pinned ETTh2 file instead of fetching it")
    args = parser.parse_args()
    print(run(args.selection, args.output, args.csv))
