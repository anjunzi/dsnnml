"""Select a CPU GNN by validation only, then evaluate its frozen ONNX on fresh conditions."""

import argparse
import hashlib
import io
import json
import math
import re
import time
from copy import deepcopy
from pathlib import Path

import numpy as np

from dsnnml.domain.field_geometry import field_split_sizes
from scripts.run_annulus_field_benchmark import SPLIT_SEED, prepare, reference_arrays, write_json

PROTOCOL = "annulus-validation-first-v1"
SAMPLES, SELECTION_SEED, EVALUATION_ROWS, EVALUATION_SEED = 512, 2026112901, 128, 2026112902
SCHEDULE = {"lr-003": .003, "lr-010": .01}
EPOCHS, PATIENCE, RIDGE = 6, 3, .01


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def policy():
    return dict(protocol=PROTOCOL, selection_rows=SAMPLES, selection_seed=SELECTION_SEED,
                evaluation_rows=EVALUATION_ROWS, evaluation_seed=EVALUATION_SEED,
                historical_selection_input_used=False, split_seed=SPLIT_SEED, split_ratios=[.7, .15, .15],
                epochs=EPOCHS, early_stopping_patience=PATIENCE, candidate_learning_rates=SCHEDULE,
                score="summary.best_val_loss", tie_break="candidate_id", ridge_penalty=RIDGE)


def rank(candidates):
    if set(candidates) != set(SCHEDULE):
        raise ValueError("selection requires all preregistered candidates")
    for row in candidates.values():
        score, epoch = row["best_val_loss"], row["best_epoch"]
        if (type(score) not in (int, float) or not math.isfinite(score) or score < 0
                or type(epoch) is not int or not 1 <= epoch <= EPOCHS):
            raise ValueError("invalid validation evidence")
    return min(candidates, key=lambda name: (candidates[name]["best_val_loss"], name))


def submit(api, order):
    response = api.post("/production-orders/validate", json=order)
    if response.status_code != 200 or not response.json()["submission_ready"]:
        raise RuntimeError(response.text)
    response = api.post("/production-orders", json=order)
    response.raise_for_status()
    job_id = response.json()["job_id"]
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        response = api.get(f"/jobs/{job_id}")
        response.raise_for_status()
        run = response.json()
        if run["status"] in {"failed", "canceled"}:
            raise RuntimeError(f"candidate {job_id} {run['status']}: {run.get('error')}")
        if run["status"] == "succeeded":
            summary = run["summary"]
            return job_id, {k: summary[k] for k in ("best_val_loss", "best_epoch")}
        time.sleep(.2)
    raise TimeoutError(f"candidate {job_id} exceeded the polling budget")


def select(workspace):
    import onnx  # noqa: F401 -- qualified native initialization order
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=False)
    frozen = workspace / "protocol.json"
    write_json(frozen, policy())
    order_path = prepare(workspace / "selection", SAMPLES, generation_seed=SELECTION_SEED)
    base = json.loads(order_path.read_bytes())
    candidates = {}
    with TestClient(create_app(jobs_dir=workspace / "runs")) as api:
        for name, lr in SCHEDULE.items():
            order = deepcopy(base)
            order["name"] = f"Annulus validation {name}"
            node = next(n for n in order["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
            node["parameters"].update(lr=lr, epochs=EPOCHS, early_stopping_patience=PATIENCE)
            job_id, evidence = submit(api, order)
            candidates[name] = dict(job_id=job_id, learning_rate=lr, **evidence)
        winner = rank(candidates)
        job = candidates[winner]["job_id"]
        response = api.get(f"/jobs/{job}/model")
        response.raise_for_status()
        model = response.content
    pod = workspace / "runs" / job / "checkpoints/pod-pod.pt"
    with (workspace / "selected.onnx").open("xb") as stream:
        stream.write(model)
    report = workspace / "selection_report.json"
    write_json(report, dict(protocol_sha256=sha(frozen.read_bytes()), candidates=candidates, selected=winner,
                           selection_npz_sha256=base["data_bindings"]["pod.snapshots"]["checksum"][7:],
                           selected_onnx_sha256=sha(model), selected_pod_sha256=sha(pod.read_bytes())))
    return report


def load_selection(workspace):
    protocol = (workspace / "protocol.json").read_bytes()
    raw = (workspace / "selection_report.json").read_bytes()
    report = json.loads(raw)
    candidates, winner = report["candidates"], report["selected"]
    if (json.loads(protocol) != policy() or report["protocol_sha256"] != sha(protocol)
            or winner != rank(candidates)
            or any(candidates[name]["learning_rate"] != lr for name, lr in SCHEDULE.items())):
        raise ValueError("selection disagrees with the frozen validation policy")
    job = candidates[winner]["job_id"]
    if not re.fullmatch(r"[0-9a-f]{12}", job):
        raise ValueError("invalid selected job identity")
    dataset = (workspace / "selection/annulus_reference.npz").read_bytes()
    model = (workspace / "selected.onnx").read_bytes()
    pod = (workspace / "runs" / job / "checkpoints/pod-pod.pt").read_bytes()
    expected = [report[k] for k in ("selection_npz_sha256", "selected_onnx_sha256", "selected_pod_sha256")]
    if expected != [sha(payload) for payload in (dataset, model, pod)]:
        raise ValueError("frozen selection artifact checksum mismatch")
    return report, sha(raw), dataset, model, pod


def ensure_disjoint(evaluation, *other_groups):
    evaluation_keys = {tuple(row) for row in evaluation}
    if len(evaluation_keys) != len(evaluation) or any(evaluation_keys.intersection(map(tuple, group)) for group in other_groups):
        raise ValueError("evaluation conditions are not disjoint")


def evaluate(workspace):
    import onnx  # noqa: F401 -- qualified native initialization order
    import onnxruntime as ort
    import torch

    report, selection_sha, dataset, model, pod = load_selection(workspace)
    final = workspace / "evaluation"
    final.mkdir(exist_ok=False)
    with np.load(io.BytesIO(dataset), allow_pickle=False) as data:
        x, y = data["conditions"], data["fields"]
    tr, va, auxiliary = field_split_sizes(len(x), .70, .15)
    indices = torch.randperm(len(x), generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()[:tr]
    # Only the selected service Run's committed basis and training rows fit the baseline.
    state = torch.load(io.BytesIO(pod), map_location="cpu", weights_only=True)["state_dict"]
    basis = state["basis"].numpy().astype(np.float64)
    mean = state["field_mean"].numpy().astype(np.float64)
    np.testing.assert_allclose(y[indices].mean(axis=0, dtype=np.float64), mean, rtol=1e-5, atol=1e-7)
    x_train = np.column_stack((np.ones(tr), x[indices]))
    penalty = np.diag([0., RIDGE, RIDGE, RIDGE, RIDGE])
    weights = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ ((y[indices] - mean) @ basis))

    conditions, target = reference_arrays(EVALUATION_ROWS, EVALUATION_SEED)
    historical_conditions, _ = reference_arrays(512, 31)
    ensure_disjoint(conditions, x, historical_conditions)
    dataset_path = final / "independent_reference.npz"
    np.savez_compressed(dataset_path, conditions=conditions, fields=target)
    ridge = (np.column_stack((np.ones(len(conditions)), conditions)) @ weights) @ basis.T + mean
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
    gnn, = session.run(None, {session.get_inputs()[0].name: conditions})

    def metrics(prediction):
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError("invalid comparison prediction")
        error = prediction.astype(np.float64) - target
        return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                    relative_l2=float((np.linalg.norm(error, axis=1) /
                                       np.maximum(np.linalg.norm(target - mean, axis=1), 1e-12)).mean()))

    destination = final / "comparison_report.json"
    write_json(destination, dict(protocol=PROTOCOL, selection_report_sha256=selection_sha,
                                 selected=report["selected"], selected_onnx_sha256=report["selected_onnx_sha256"],
                                 independent_npz_sha256=sha(dataset_path.read_bytes()),
                                 training_rows=tr, validation_rows=va, service_auxiliary_rows=auxiliary,
                                 independent_rows=len(conditions), pod_rank=basis.shape[1],
                                 gnn=metrics(gnn), pod_ridge=metrics(ridge), status="analytic_reference_only"))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "evaluate"))
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    print((select if args.phase == "select" else evaluate)(args.workspace.resolve()))


if __name__ == "__main__":
    main()
