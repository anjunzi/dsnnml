"""Prepare a deterministic annulus reference field; optionally compare GNN and ridge on CPU."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RINGS, SECTORS, SPLIT_SEED = 16, 32, 42


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def reference_arrays(samples, seed):
    if not 32 <= samples <= 2048:
        raise ValueError("annulus benchmark supports 32..2048 conditions")
    rng = np.random.default_rng(seed)
    conditions = rng.uniform(-1, 1, (samples, 4)).astype(np.float32)
    radius = np.linspace(.35, 1., RINGS)[None, :, None]
    theta = (2 * np.pi * np.arange(SECTORS) / SECTORS)[None, None, :]
    a, b, c, d = (column[:, None, None] for column in conditions.T.astype(np.float64))
    fields = (a * radius * np.cos(theta) + b * radius**2 * np.sin(2 * theta)
              + .45 * c * d * radius * np.cos(3 * theta) + .35 * c**2 * radius * np.sin(theta)).reshape(samples, -1)
    return conditions, fields.astype(np.float32)


def prepare(output: Path, samples: int = 512, *, generation_seed: int = 31) -> Path:
    output = output.resolve()
    conditions, fields = reference_arrays(samples, generation_seed)
    output.mkdir(parents=True, exist_ok=False)
    dataset = output / "annulus_reference.npz"
    np.savez_compressed(dataset, conditions=conditions, fields=fields)
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    source = ROOT / "sample_data/minimal_field_chain/production_order.local.json"
    recipe = json.loads(source.read_text(encoding="utf-8"))["recipe_snapshot"]
    recipe.update(graph_id="annulus-reference-v1", name="Analytic annulus field benchmark")
    recipe["nodes"] = [node for node in recipe["nodes"] if node["component"] != "PINNConstraint"]
    network = next(node for node in recipe["nodes"] if node["node_id"] == "network")
    network["parameters"].update(n_rings=RINGS, n_sectors=SECTORS, n_vars=1, split_seed=SPLIT_SEED,
                                 hidden_dim=16, epochs=6, early_stopping_patience=3, lr=.003)
    binding = dict(artifact_id="annulus-reference-v1", version="v1-" + digest[:16], uri=dataset.as_uri(),
                   kind="dataset", format="npz", checksum="sha256:" + digest,
                   metadata=dict(contract_id="annulus-field-pairs-v1", rows=samples, condition_columns=4,
                                 field_columns=RINGS * SECTORS, synthetic=True))
    order = dict(name="Analytic annulus field", recipe_snapshot=recipe,
                 data_bindings={"pod.snapshots": binding, "network.conditions": binding}, device="cpu",
                 initialization_policy="fresh", requested_delivery_format="onnx",
                 delivery_options=dict(onnx_simplify=False, fmu_readiness_check=False))
    write_json(output / "benchmark_manifest.json", dict(
        protocol="annulus-reference-v1", checksum="sha256:" + digest, conditions=samples, rings=RINGS,
        sectors=SECTORS, variables=1, field_order="ring then sector", generation_seed=generation_seed,
        split_seed=SPLIT_SEED, ridge_penalty=.01, source="dimensionless analytic reference, not CFD or engine measurements",
    ))
    path = output / "production_order.local.json"
    write_json(path, order)
    return path


def compare(output: Path, samples: int) -> Path:
    import onnx  # noqa: F401 -- qualified native initialization order
    import onnxruntime as ort
    import torch
    from fastapi.testclient import TestClient

    from dsnnml.domain.field_geometry import field_split_sizes
    from dsnnml.service.app import create_app

    order_path = prepare(output, samples)
    output = order_path.parent
    order = json.loads(order_path.read_bytes())
    jobs = output / "runs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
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
            state = response.json()
            if state["status"] in {"canceled", "failed"}:
                raise RuntimeError(f"Annulus run failed: {state.get('error')}")
            if state["status"] == "succeeded":
                break
            time.sleep(.2)
        else:
            raise RuntimeError("Annulus run exceeded polling budget")
        response = api.get(f"/jobs/{job_id}/model")
        response.raise_for_status()
        model_bytes = response.content

    # Share the actual committed POD basis and mean, not a separately fitted
    # decomposition. Read only this freshly created local checkpoint.
    checkpoint = torch.load(jobs / job_id / "checkpoints/pod-pod.pt", map_location="cpu", weights_only=True)
    basis = checkpoint["state_dict"]["basis"].numpy().astype(np.float64)
    mean = checkpoint["state_dict"]["field_mean"].numpy().astype(np.float64)
    with np.load(output / "annulus_reference.npz", allow_pickle=False) as data:
        x, y = data["conditions"], data["fields"]
    train, validation, holdout = field_split_sizes(samples, .70, .15)
    permutation = torch.randperm(samples, generator=torch.Generator().manual_seed(SPLIT_SEED)).numpy()
    tr, te = permutation[:train], permutation[train + validation:]
    np.testing.assert_allclose(y[tr].mean(axis=0, dtype=np.float64), mean, rtol=1e-5, atol=1e-7)
    x_train = np.column_stack((np.ones(train), x[tr]))
    x_test = np.column_stack((np.ones(holdout), x[te]))
    regularizer = np.diag([0., .01, .01, .01, .01])
    weights = np.linalg.solve(x_train.T @ x_train + regularizer, x_train.T @ ((y[tr] - mean) @ basis))
    ridge = (x_test @ weights) @ basis.T + mean

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
    gnn, = session.run(None, {session.get_inputs()[0].name: x[te]})
    target = y[te].astype(np.float64)

    def metrics(prediction):
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError("annulus prediction differs from the fixed field contract")
        error = prediction - target
        return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(np.square(error).mean())),
                    relative_l2=float((np.linalg.norm(error, axis=1) /
                                       np.maximum(np.linalg.norm(target - mean, axis=1), 1e-12)).mean()))

    destination = output / "comparison_report.json"
    write_json(destination, dict(job_id=job_id, train=train, validation=validation, holdout=holdout,
                                 pod_rank=basis.shape[1], epochs=6, onnx_sha256=hashlib.sha256(model_bytes).hexdigest(),
                                 gnn=metrics(gnn), pod_ridge=metrics(ridge), status="analytic_reference_only"))
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--run-cpu", action="store_true", help="Submit a new isolated CPU benchmark Run")
    args = parser.parse_args()
    print((compare if args.run_cpu else prepare)(args.output, args.samples))


if __name__ == "__main__":
    main()
