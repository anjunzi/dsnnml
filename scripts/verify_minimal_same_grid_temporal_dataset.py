"""Verify two independent temporal orders over owned loopback HTTP by default."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts._smoke_http import smoke_client  # noqa: E402
from scripts.generate_minimal_same_grid_temporal_dataset import generate  # noqa: E402


def verify(directory, *, device="cpu", transport="http"):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=False)
    report = {"status": "failed", "device": device, "runs": [], "scope": "synthetic API smoke, not engineering acceptance"}
    try:
        generate(directory / "data")
        request = json.loads((directory / "data/production_order.local.json").read_text(encoding="utf-8"))
        request["device"] = device
        with smoke_client(directory / "jobs", 120, transport) as (client, info):
            report.update(info)
            response = client.post("/datasets/validate", json={"contract_id": "same-grid-temporal-v1",
                "artifact": request["data_bindings"]["pod.snapshots"], "parameters": request["recipe_snapshot"]["metadata"]["temporal_data"]})
            response.raise_for_status()
            if not response.json()["valid"]:
                raise ValueError(str(response.json()))
            ids = []
            for _ in range(2):
                response = client.post("/production-orders", json=request)
                response.raise_for_status()
                ids.append(response.json()["job_id"])
            if len(set(ids)) != 2:
                raise ValueError("two orders did not receive independent Run IDs")
            for job_id in ids:
                deadline = time.monotonic() + 120
                while True:
                    response = client.get(f"/jobs/{job_id}")
                    response.raise_for_status()
                    status = response.json()
                    if status["status"] in {"succeeded", "failed", "canceled"}:
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError(job_id)
                    time.sleep(0.2)
                if status["status"] != "succeeded":
                    raise RuntimeError(str(status.get("error")))
                card_response = client.get(f"/jobs/{job_id}/card")
                card_response.raise_for_status()
                card = card_response.json()
                if card["job_id"] != job_id:
                    raise ValueError("cross-Run model card identity mismatch")
                response = client.get(f"/jobs/{job_id}/model")
                response.raise_for_status()
                onnx.checker.check_model(onnx.load_from_string(response.content))
                session = ort.InferenceSession(response.content, providers=["CPUExecutionProvider"])
                from dsnnml.training.temporal_field_data import load_temporal_field
                data = load_temporal_field(directory / "data/snapshots_minimal.npz", **request["recipe_snapshot"]["metadata"]["temporal_data"])
                histories = np.stack([data.flat_fields[window].reshape(-1) for window, _ in data.plans["test"]])
                targets = np.stack([data.flat_fields[index] for _, index in data.plans["test"]]).astype(np.float64)
                predictions = session.run(None, {"history": histories})[0]
                measured = float(np.square(predictions.astype(np.float64) - targets).mean())
                np.testing.assert_allclose(measured, card["evaluation"]["summary"]["mse"], rtol=1e-5, atol=1e-6)
                single = session.run(None, {"history": histories[:1]})[0]
                np.testing.assert_allclose(single, predictions[:1], rtol=1e-5, atol=1e-6)
                report["runs"].append({"job_id": job_id, "status": status["status"], "mse": measured,
                                       "acceptance_status": status["acceptance_status"], "onnx_bytes": len(response.content)})
        report["status"] = "succeeded"
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    (directory / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--transport", choices=["http", "in-process"], default="http")
    args = parser.parse_args()
    if args.output_dir:
        report = verify(args.output_dir, device=args.device, transport=args.transport)
    else:
        with tempfile.TemporaryDirectory(prefix="dsnnml-temporal-http-") as temporary:
            report = verify(Path(temporary) / "evidence", device=args.device, transport=args.transport)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "succeeded" else 1


if __name__ == "__main__":
    raise SystemExit(main())
