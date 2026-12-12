"""Temporal S3 still refuses data contracts outside the qualified admission slice."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_https_transport import connect
from tests.service.test_s3_rbf_stage import snapshot


def test_prepared_versioned_temporal_s3_unqualified_contract_cannot_submit(tmp_path):
    sample = Path(__file__).resolve().parents[2] / "sample_data/minimal_same_grid_temporal"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    request["initialization_policy"] = "fresh"
    reference = request["data_bindings"]["pod.snapshots"]
    # A prepared, fixed-version NPZ alone does not qualify this execution shape.
    reference["metadata"]["contract_id"] = "unqualified-temporal-contract"
    reference["uri"] = "s3://test-bucket/data/temporal.npz?versionId=v1"
    content = (sample / "snapshots_minimal.npz").read_bytes()
    reference["checksum"] = "sha256:" + hashlib.sha256(content).hexdigest()
    with s3_https_fixture(tmp_path) as fixture, connect(
            fixture, max_object_bytes=1024 * 1024, write_prefixes=()) as store:
        fixture.seed("data/temporal.npz", content, "v1")
        configuration = {"schema_version": "s3-production-service-v1", "profile": asdict(store.profile),
            "cache_root": str(tmp_path / "cache"),
            "approved_sources": [{"artifact": reference, "size_bytes": len(content)}]}
        path = tmp_path / "service.json"
        path.write_text(json.dumps(configuration), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with config.open_inputs(prepare=True, access_key="synthetic", secret_key="synthetic-not-a-secret") as inputs:
            before = snapshot(tmp_path / "cache")
            assert any(name.endswith("payload.npz") for name in before)
            with TestClient(create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
                graph = api.post("/model-graphs/validate", json={"graph": request["recipe_snapshot"]})
                assert graph.status_code == 200 and graph.json()["production_ready"], graph.text
                preview = api.post("/production-orders/validate", json=request)
                assert preview.status_code == 200 and not preview.json()["submission_ready"], preview.text
                response = api.post("/production-orders", json=request)
                assert response.status_code == 422, response.text
                assert response.json()["error"]["code"] == "S3_INPUT_NOT_READY"
                assert api.get("/jobs").json()["jobs"] == []
                assert api.get("/production-orders").json()["orders"] == []
            assert snapshot(tmp_path / "cache") == before
