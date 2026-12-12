"""One-shot evaluation of a frozen SKAB candidate on three new experiments."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from dsnnml.training.anomaly_metrics import binary_anomaly_report
from scripts.diagnose_frozen_benchmarks import pinned, session
from scripts.prepare_skab_benchmark import COMMIT, ROOT_URL, windows
from scripts.verify_etth1_transfer import sha, write_json

FILES = [f"data/valve1/{i}.csv" for i in (3, 4, 5)]
REPORT_SHA = "4a493642ae63b9f11db4db9f5e7aa87193b5da4de52338f0ad0ceceb7d6bb58e"
CARD_SHA = "a5b9bb872c73e2b3e300d72b9236d56f9331c59c7ad5fcbcd7038f6c4ef9a89e"
MODEL_SHA = "9520c7d813dbea4bb2effae463a2894a931e6fbf9585138240f8b6f1bb4e077b"


def verify_blob(raw, size, digest):
    actual = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    if len(raw) != size or actual != digest:
        raise ValueError("SKAB experiment source identity changed")


def score(runtime, x, labels, threshold):
    result, = runtime.run(None, {"windows": x.reshape(len(x), -1)})
    if result.shape != (len(x), 2) or not np.array_equal(result[:, 1], result[:, 0] > threshold):
        raise ValueError("frozen ONNX alarm does not match threshold")
    return result[:, 0], binary_anomaly_report(result[:, 0], labels, threshold)


def official_identities(paths):
    request = Request(f"https://api.github.com/repos/waico/SKAB/git/trees/{COMMIT}?recursive=1",
                      headers={"Accept": "application/vnd.github+json", "User-Agent": "DSNNML-benchmark"})
    with urlopen(request, timeout=25) as response:
        raw = response.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("official repository metadata exceeds budget")
    tree = json.loads(raw)
    if tree.get("sha") != COMMIT or tree.get("truncated") is not False:
        raise ValueError("official repository tree is not complete or pinned")
    entries = {entry["path"]: entry for entry in tree["tree"]}
    identities = {}
    for path in paths:
        meta = entries.get(path, {})
        if (meta.get("type") != "blob" or type(meta.get("size")) is not int
                or not 0 < meta["size"] <= 256 * 1024 or len(meta.get("sha", "")) != 40):
            raise ValueError("unexpected official SKAB file metadata")
        identities[path] = dict(size=meta["size"], git_blob=meta["sha"])
    return identities


def run(candidate, output):
    selection = json.loads(pinned(candidate / "development_report.json", REPORT_SHA))
    if selection["selected_development_budget"] != 2:
        raise ValueError("frozen development decision changed")
    job = candidate / "epochs-2/runs/069de2c373b7"
    card = json.loads(pinned(job / "card.json", CARD_SHA))
    model = pinned(job / "onnx/blackbox_step.onnx", MODEL_SHA)
    threshold = card["extra"]["calibration"]["threshold"]
    if threshold != selection["candidates"]["2"]["threshold"]:
        raise ValueError("candidate threshold identity changed")
    output.mkdir(parents=True, exist_ok=False)
    # Metadata is pinned to the immutable commit, and all three identities are
    # written before any labelled CSV is retrieved or scored.
    identities = {}
    request = Request(f"https://api.github.com/repos/waico/SKAB/git/trees/{COMMIT}?recursive=1",
                      headers={"Accept": "application/vnd.github+json", "User-Agent": "DSNNML-benchmark"})
    with urlopen(request, timeout=25) as response:
        tree_bytes = response.read(1024 * 1024 + 1)
    if len(tree_bytes) > 1024 * 1024:
        raise ValueError("official repository metadata exceeds budget")
    tree = json.loads(tree_bytes)
    if tree.get("sha") != COMMIT or tree.get("truncated") is not False:
        raise ValueError("official repository tree is not complete or pinned")
    entries = {entry["path"]: entry for entry in tree["tree"]}
    for path in FILES:
        meta = entries.get(path, {})
        if (meta.get("path") != path or meta.get("type") != "blob"
                or type(meta.get("size")) is not int or not 0 < meta["size"] <= 256 * 1024
                or len(meta.get("sha", "")) != 40):
            raise ValueError("unexpected official SKAB file metadata")
        identities[path] = dict(size=meta["size"], git_blob=meta["sha"])
    protocol = output / "protocol.json"
    write_json(protocol, dict(protocol="skab-new-experiments-frozen-v1", commit=COMMIT, files=identities,
        model_sha256=MODEL_SHA, card_sha256=CARD_SHA, threshold=threshold,
        metrics=["false_positive_rate", "recall", "precision", "f1", "roc_auc", "confusion_matrix"],
        normal_alarm_limit=.10, threshold_adjustment=False, one_shot=True,
        scope="known_skab_testbed_new_experiments_not_unknown_equipment"))
    runtime = session(model)
    rows, scores, labels = {}, [], []
    raw_dir = output / "raw"
    raw_dir.mkdir()
    for path, identity in identities.items():
        with urlopen(ROOT_URL + path, timeout=25) as response:
            raw = response.read(identity["size"] + 1)
        verify_blob(raw, identity["size"], identity["git_blob"])
        with (raw_dir / Path(path).name).open("xb") as file:
            file.write(raw)
        frame = pd.read_csv(io.BytesIO(raw), sep=";")
        x, y = windows(frame, True)
        observed, report = score(runtime, x, y, threshold)
        rows[path] = dict(raw_sha256=sha(raw), source_rows=len(frame), windows=len(y),
                          normal_windows=int(np.sum(y == 0)), positive_windows=int(np.sum(y == 1)), **report)
        scores.append(observed)
        labels.append(y)
        write_json(output / (Path(path).stem + "-report.json"), rows[path])
    aggregate = binary_anomaly_report(np.concatenate(scores), np.concatenate(labels), threshold)
    result = output / "acceptance.json"
    write_json(result, dict(protocol_sha256=sha(protocol.read_bytes()), onnx_sha256=MODEL_SHA,
        threshold=threshold, experiments=rows, aggregate=aggregate,
        normal_alarm_gate_passed=all(v["metrics"]["false_positive_rate"] <= .10 for v in rows.values()),
        retrained=False, threshold_changed=False, production_approved=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(run(args.candidate, args.output))
