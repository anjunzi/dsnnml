"""Verify checked-in coupling examples against a local or deployed HTTP app."""
# ruff: noqa: E402, I001
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.verify_deployed_service import ServiceClient


def verify(request, cases_path: Path):
    results = []
    for case in json.loads(cases_path.read_text(encoding="utf-8")):
        result = request("POST", case["path"], case["request"])
        for field, expected in case["expected"].items():
            if result.get(field) != expected:
                raise RuntimeError(f"{case['name']}.{field}: expected {expected}, got {result.get(field)}")
        if result.get("schema_version") != "1.0" or result.get("device") != "cpu":
            raise RuntimeError("unexpected coupling contract/runtime")
        results.append({"case": case["name"], "action": result["action"], "passed": True})
    return {"cases": results, "passed": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", help="Existing internal HTTP service; omit for isolated TestClient")
    parser.add_argument("--cases", type=Path, default=ROOT / "sample_data/coupling_api/cases.json")
    args = parser.parse_args()
    if args.base_url:
        result = verify(ServiceClient(args.base_url).request, args.cases)
    else:
        from fastapi.testclient import TestClient
        from dsnnml.service.app import create_app

        with tempfile.TemporaryDirectory(prefix="dsnnml-coupling-") as directory:
            with TestClient(create_app(jobs_dir=directory)) as client:
                def request(method, path, body):
                    response = client.request(method, path, json=body)
                    response.raise_for_status()
                    return response.json()

                result = verify(request, args.cases)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
