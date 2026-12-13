# ruff: noqa: E402, I001
"""Run all four reduction/ROM sample orders through the real HTTP chain."""

from __future__ import annotations
import typing as _typing

import argparse
import json
import sys
import tempfile
import time
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dsnnml.service.app import create_app
from scripts.prepare_sample_data import load_verification_order

DEFAULT_SAMPLE_DIR = ROOT / "sample_data" / "minimal_reduction_rom"
REQUESTS = {
    "pod": "PODReducer",
    "dmd": "DMDReducer",
    "krylov": "KrylovReducer",
    "balanced_truncation": "BalancedTruncationReducer",
}


def _wait_terminal(client: TestClient, job_id: str, timeout: float) -> _typing.Dict[str, Any]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        response.raise_for_status()
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.2)
    raise TimeoutError(f"job {job_id} did not finish within {timeout} seconds")


def _verify_order(
    client: TestClient, request_path: Path, component: str, timeout: float
) -> _typing.Dict[str, Any]:
    request = load_verification_order(request_path)
    graph = client.post(
        "/model-graphs/validate", json={"graph": request["recipe_snapshot"]}
    )
    graph.raise_for_status()
    if not graph.json().get("production_ready"):
        raise RuntimeError(f"{component} graph is not production ready: {graph.json()}")
    submit = client.post("/production-orders", json=request)
    if submit.status_code != 202:
        raise RuntimeError(f"{component} production order rejected: {submit.text}")
    reference = submit.json()
    info = _wait_terminal(client, reference["job_id"], timeout)
    if info["status"] != "succeeded":
        raise RuntimeError(f"{component} production job failed: {info.get('error')}")
    stages = client.get(f"/jobs/{reference['job_id']}/stages").json()
    if [item["component"] for item in stages] != [component]:
        raise RuntimeError(f"unexpected {component} stages: {stages}")
    stage = stages[0]
    if stage["execution_runtime"]["executor"] != "node_process":
        raise RuntimeError(f"{component} did not use node_process")
    card = client.get(f"/jobs/{reference['job_id']}/card")
    card.raise_for_status()
    if card.json()["architecture"] != component:
        raise RuntimeError(f"unexpected {component} model card")
    bundle = client.get(f"/jobs/{reference['job_id']}/bundle")
    bundle.raise_for_status()
    with zipfile.ZipFile(BytesIO(bundle.content)) as archive:
        names = set(archive.namelist())
        if not {"manifest.json", "report.json"} <= names:
            raise RuntimeError(f"{component} bundle is incomplete: {sorted(names)}")
        manifest = json.loads(archive.read("manifest.json"))
    if manifest["component"] != component:
        raise RuntimeError(f"{component} bundle manifest identity mismatch")
    return {
        "order_id": reference["order_id"],
        "job_id": reference["job_id"],
        "status": info["status"],
        "execution_shape": info["summary"]["execution_shape"],
        "component": component,
        "executor": stage["execution_runtime"]["executor"],
        "bundle_bytes": len(bundle.content),
    }


def verify(sample_dir: Path, jobs_dir: Path, timeout: float) -> _typing.Dict[str, Any]:
    app = create_app(jobs_dir=jobs_dir, max_workers=1)
    results = {}
    with TestClient(app) as client:
        for key, component in REQUESTS.items():
            request_path = sample_dir / f"production_order.{key}.local.json"
            results[key] = _verify_order(client, request_path, component, timeout)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=DEFAULT_SAMPLE_DIR)
    parser.add_argument("--jobs-dir", type=Path)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    if args.jobs_dir is not None:
        result = verify(args.sample_dir.resolve(), args.jobs_dir.resolve(), args.timeout)
    else:
        with tempfile.TemporaryDirectory(prefix="dsnnml-minimal-reduction-") as directory:
            result = verify(args.sample_dir.resolve(), Path(directory), args.timeout)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
