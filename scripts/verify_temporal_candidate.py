"""Generate synthetic temporal candidate inputs and verify owned loopback HTTP."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dsnnml.domain.artifacts import ArtifactRef  # noqa: E402
from dsnnml.training.temporal_field_data import load_temporal_field  # noqa: E402
from scripts._smoke_http import smoke_client  # noqa: E402
from scripts.generate_minimal_same_grid_temporal_dataset import generate  # noqa: E402
from scripts.verify_installed_evolution import wait  # noqa: E402


def file_hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


def verify(root, device):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "device": device, "synthetic": True, "production_approved": False}
    try:
        generate(root / "parent")
        order = json.loads((root / "parent/production_order.local.json").read_text(encoding="utf-8"))
        order["device"] = device
        parameters = order["recipe_snapshot"]["metadata"]["temporal_data"]
        refs = {}
        # Role-specific offsets are synthetic fixtures, not independent engineering evidence.
        for role, offset in (("candidate", .2), ("retention_data", .05), ("adaptation_data", .25)):
            with np.load(root / "parent/snapshots_minimal.npz", allow_pickle=False) as data:
                path = root / (role + ".npz")
                np.savez(path, times=data["times"], snapshots=data["snapshots"] + np.float32(offset))
            refs[role] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz", metadata={
                "contract_id": "same-grid-temporal-v1", "dataset_version": role + "-synthetic-v1",
                "point_ids": parameters["point_ids"], "field_variables": parameters["field_variables"]}).to_dict()
        body = {"artifact": refs["candidate"], "reason": "synthetic temporal HTTP smoke", "epochs": 2,
                "batch_size": 7, "lr": .0001, "seed": 42,
                "assessment": {role: refs[role] for role in ("retention_data", "adaptation_data")}}
        (root / "candidate_request.local.json").write_text(json.dumps(body, indent=2), encoding="utf-8")
        with smoke_client(root / "jobs", 180, "http") as (client, transport):
            report.update(transport)
            response = client.post("/production-orders", json=order)
            response.raise_for_status()
            parent = response.json()["job_id"]
            wait(client, parent)
            before = file_hashes(root / "jobs" / parent)
            response = client.post(f"/jobs/{parent}/candidates/validate", json=body)
            response.raise_for_status()
            if not response.json()["eligible"]:
                raise ValueError(str(response.json()))
            response = client.post(f"/jobs/{parent}/candidates", json=body)
            response.raise_for_status()
            candidate = response.json()["job_id"]
            status = wait(client, candidate)
            comparison = status["summary"]["candidate_assessment"]
            for label, job_id in (("parent", parent), ("candidate", candidate)):
                response = client.get(f"/jobs/{job_id}/model")
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != comparison["model_sha256"][label]:
                    raise ValueError("assessment model identity mismatch")
                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                session = ort.InferenceSession(response.content, sess_options=options, providers=["CPUExecutionProvider"])
                for role in ("retention_data", "adaptation_data"):
                    data = load_temporal_field(root / (role + ".npz"), **parameters)
                    histories = np.stack([data.flat_fields[window].reshape(-1) for window, _ in data.plans["test"]])
                    targets = np.stack([data.flat_fields[index] for _, index in data.plans["test"]]).astype(np.float64)
                    prediction = session.run(None, {"history": histories})[0]
                    np.testing.assert_allclose(session.run(None, {"history": histories[:1]})[0], prediction[:1], rtol=1e-5, atol=1e-6)
                    mse = float(np.square(prediction.astype(np.float64) - targets).mean())
                    np.testing.assert_allclose(mse, comparison["datasets"][role][label + "_metrics"]["aggregate_mse"],
                                               rtol=1e-5, atol=1e-6)
            if before != file_hashes(root / "jobs" / parent):
                raise ValueError("parent files changed")
            report.update(status="succeeded", parent_job_id=parent, candidate_job_id=candidate,
                          parent_unchanged=True, independent_mse_verified=True, dynamic_batch_verified=True,
                          assessment=comparison)
        # Success is committed before maintenance; await owned service shutdown.
        if list((root / "jobs" / candidate / "checkpoints/in_progress").glob("*-resume.json")):
            raise ValueError("successful candidate epoch not cleaned")
        report["own_epoch_cleaned"] = True
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    (root / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing directories are refused")
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    args = parser.parse_args()
    result = verify(args.output_dir, args.device)
    print(json.dumps({key: value for key, value in result.items() if key != "assessment"}, indent=2))
    raise SystemExit(0 if result["status"] == "succeeded" else 1)
