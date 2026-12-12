"""Compare two fixed CPU configurations using only the ETTh1 validation loss."""

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

from scripts.prepare_etth1_benchmark import prepare


def run(csv: Path, output: Path, sha256: str) -> Path:
    import onnx  # noqa: F401 -- qualified native initialization order
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app

    order_path = prepare(csv, output, source_sha256=sha256, selection_only=True)
    output = order_path.parent
    order = json.loads(order_path.read_bytes())
    candidates = []
    # Same data, seed, preprocessing and loss for both; no reported test
    # metric or earlier run artifact enters this comparison.
    schedule = (("lr-3e-4", 0.0003), ("lr-3e-3", 0.003))
    with TestClient(create_app(jobs_dir=output / "runs")) as api:
        for name, lr in schedule:
            candidate = deepcopy(order)
            candidate["name"] = "ETTh1 selection " + name
            candidate["recipe_snapshot"]["nodes"][0]["parameters"].update(
                epochs=6, early_stopping_patience=3, lr=lr,
            )
            response = api.post("/production-orders/validate", json=candidate)
            if response.status_code != 200 or not response.json()["submission_ready"]:
                raise RuntimeError("ETTh1 selection preflight rejected: " + response.text)
            response = api.post("/production-orders", json=candidate)
            response.raise_for_status()
            job_id = response.json()["job_id"]
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                response = api.get(f"/jobs/{job_id}")
                response.raise_for_status()
                result = response.json()
                if result["status"] in {"failed", "canceled"}:
                    raise RuntimeError(f"ETTh1 candidate {job_id} {result['status']}: {result.get('error')}")
                if result["status"] == "succeeded":
                    break
                time.sleep(.2)
            else:
                raise RuntimeError(f"ETTh1 candidate {job_id} exceeded polling budget")
            score = float(result["summary"]["best_val_loss"])
            if not math.isfinite(score) or score < 0:
                raise ValueError("ETTh1 candidate returned invalid validation loss")
            candidates.append(dict(candidate=name, job_id=job_id, best_val_loss=score,
                                   best_epoch=result["summary"]["best_epoch"], learning_rate=lr))
    selected = min(candidates, key=lambda row: (row["best_val_loss"], row["candidate"]))
    report = dict(protocol="etth1-hourly-selection-v1", source_sha256=sha256.lower(),
                  selection_score="best_val_loss", original_holdout_present=False,
                  candidates=candidates, selected=selected["candidate"])
    destination = output / "selection_report.json"
    with destination.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(run(args.csv, args.output, args.sha256))


if __name__ == "__main__":
    main()
