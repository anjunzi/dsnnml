"""Owned HTTP smoke for the new synthetic production components."""

import argparse
import json
import tempfile
import time
from pathlib import Path

from scripts._smoke_http import smoke_client
from scripts.generate_evolution_datasets import generate


def main(kind):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fmu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="dsnnml-evolution-") as temporary:
        root = Path(temporary)
        body = generate(root / "data", kind)
        body["device"] = args.device
        if args.fmu:
            body["requested_delivery_format"] = "fmu"
        with smoke_client(root / "jobs", 120, "http") as (client, info):
            response = client.post("/production-orders", json=body)
            response.raise_for_status()
            job = response.json()["job_id"]
            deadline = time.monotonic() + 120
            while True:
                response = client.get("/jobs/" + job)
                response.raise_for_status()
                status = response.json()
                if status["status"] in {"succeeded", "failed", "canceled"}:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError(job)
                time.sleep(.2)
            if status["status"] != "succeeded":
                raise RuntimeError(str(status))
            for artifact in (["model", "card", "fmu"] if args.fmu else ["model", "card"]):
                result = client.get("/jobs/" + job + "/" + artifact)
                result.raise_for_status()
                if not result.content:
                    raise ValueError("empty delivery")
            print(json.dumps({"status": "succeeded", "kind": kind, "device": args.device,
                              "fmu": args.fmu, "production_approved": False, **info}, indent=2))
    return 0
