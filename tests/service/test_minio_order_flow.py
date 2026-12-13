"""Production HTTP orders: storage is a delivery obligation, not an accuracy score."""

import hashlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from dataclasses import asdict

import httpx
import onnx  # noqa: F401 -- native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_config import load_publication_config
from dsnnml.service.s3_publication_service import S3PublicationService
from dsnnml.service.s3_service_config import load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.s3_memory_support import MemoryS3
from tests.service.s3_recovery_support import terminal
from tests.service.test_lstm_snapshot_api import _request
from tests.service.test_s3_artifact_store import profile
from tests.service.test_s3_production_inputs import ROOT
from tests.service.test_s3_service_config import config_file


def test_required_publication_without_route_is_rejected_before_training(tmp_path):
    body = dict(_request(tmp_path), initialization_policy="fresh", publication_required=True)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        check = client.post("/production-orders/validate", json=body)
        assert check.status_code == 200, check.text
        assert not check.json()["submission_ready"]
        assert check.json()["error_items"][0]["code"] == "S3_PUBLICATION_NOT_AVAILABLE"
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422
        assert "S3_PUBLICATION_NOT_AVAILABLE" in response.text
        assert not client.get("/jobs").json()["jobs"]


def test_new_version_after_start_previews_without_retention_then_publishes(tmp_path):
    sample = ROOT / "sample_data/minimal_lstm_blackbox"
    body = json.loads((sample / "production_order.local.json").read_bytes())
    data = (sample / "lstm_training_minimal.parquet").read_bytes()
    body.update(initialization_policy="fresh", publication_required=True, device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    ref = body["data_bindings"]["network.training_data"]
    ref.update(uri="s3://test-bucket/data/new.parquet?versionId=v2")
    ref.setdefault("metadata", {}).update(contract_id="timeseries-supervised-v1", size_bytes=len(data))
    output = json.loads((ROOT / "contracts/examples/s3-publication-service.json").read_bytes())
    output.update(schema_version="s3-publication-service-v9",
                  components=["GNNTopologyModel", "FieldSurrogate", "LSTMBlackbox"])
    output["profile"].update(max_publication_bytes=1024**3)
    target = tmp_path / "output.json"
    target.write_text(json.dumps(output), encoding="utf-8")
    scope = load_publication_config(target, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    sdk = MemoryS3()
    outputs = S3PublicationService(scope, S3RemoteArtifactStore(scope.profile, client=sdk))
    with s3_https_fixture(tmp_path) as remote, outputs.store:
        read_only = profile(endpoint_url=remote.endpoint_url, ca_bundle=remote.ca_bundle,
                            max_object_bytes=65536, write_prefixes=(), read_prefixes=("data/",))
        path, digest = config_file(tmp_path, remote, approved_sources=[], profile=asdict(read_only),
                                   schema_version="s3-production-service-v2", max_cache_bytes=1024**3)
        config = load_s3_config(path, sha256=digest)
        with config.open_inputs(access_key="synthetic", secret_key="synthetic-not-a-secret") as inputs, TestClient(
                create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs, s3_outputs=outputs)) as client:
            remote.seed("data/new.parquet", data, "v2")
            routes = client.get("/capabilities/devices").json()["s3_routes"]
            assert routes["input_mode"] == "dynamic_versioned"
            assert set(routes["preset_publication"]) == {"LSTMBlackbox", "GNNTopologyModel", "FieldSurrogate"}
            assert routes["max_cache_bytes"] == 1024**3
            assert "api_token" not in str(routes) and "endpoint" not in str(routes)
            check = client.post("/production-orders/validate", json=body).json()
            assert check["submission_ready"], check
            assert not list((tmp_path / "cache").rglob("payload.*"))
            assert not client.get("/jobs").json()["jobs"]
            result = client.post("/production-orders", json=body)
            assert result.status_code == 202, result.text
            root = result.json()["job_id"]
            status = terminal(client, root)
            assert status["publication"]["status"] == "failed", status
            assert set(status["publication"]["objects"]) == {"model"}
            child = client.post(f"/jobs/{root}/retry", json={"idempotency_key": "publish-new"})
            assert child.status_code == 202, child.text
            done = terminal(client, child.json()["job_id"])
            assert done["status"] == done["publication"]["status"] == "succeeded", done
            assert done["publication"]["publication_only"]
            assert len(sdk.objects) == 3
            copies = list((tmp_path / "cache").rglob("payload.parquet"))
            assert len(copies) == 1
            # Synthetic missing evidence must not be repaired by an HTTP replay.
            copies[0].parent.rename(tmp_path / "retained-for-audit")
            replay = client.post("/production-orders", json=body)
            assert replay.status_code == 422 and "S3_INPUT_NOT_READY" in replay.text
            assert not list((tmp_path / "cache").rglob("payload.parquet"))
            assert len(client.get("/jobs").json()["jobs"]) == 2


def test_dynamic_order_rejects_bad_identity_scope_and_capacity_before_training(tmp_path):
    sample = ROOT / "sample_data/minimal_lstm_blackbox"
    body = json.loads((sample / "production_order.local.json").read_bytes())
    data = (sample / "lstm_training_minimal.parquet").read_bytes()
    body.update(initialization_policy="fresh", device="cpu")
    binding = body["data_bindings"]["network.training_data"]
    binding.update(uri="s3://test-bucket/data/x?versionId=v2")
    binding["metadata"] = dict(contract_id="timeseries-supervised-v1", size_bytes=len(data))
    with s3_https_fixture(tmp_path) as remote:
        remote.seed("data/x", data, "v2")
        read_only = profile(endpoint_url=remote.endpoint_url, ca_bundle=remote.ca_bundle,
                            max_object_bytes=65536, write_prefixes=(), read_prefixes=("data/",))
        for quota in (4096, 1024**3):
            path, digest = config_file(tmp_path, remote, approved_sources=[], profile=asdict(read_only),
                                       schema_version="s3-production-service-v2", max_cache_bytes=quota)
            config = load_s3_config(path, sha256=digest)
            with config.open_inputs(access_key="synthetic", secret_key="synthetic-not-a-secret") as inputs, TestClient(
                    create_app(jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as client:
                cases = [{}] if quota == 4096 else [
                    {"uri": "s3://test-bucket/data/x"}, {"uri": "s3://test-bucket/models/x?versionId=v2"},
                    {"uri": "s3://other-bucket/data/x?versionId=v2"}, {"checksum": "sha256:" + "0" * 64},
                    {"metadata": dict(binding["metadata"], size_bytes=len(data) - 1)},
                    {"metadata": dict(binding["metadata"], contract_id="annulus-field-pairs-v1")}]
                for change in cases:
                    request = dict(body, data_bindings={"network.training_data": dict(binding, **change)})
                    response = client.post("/production-orders", json=request)
                    assert response.status_code == 422 and "S3_INPUT_NOT_READY" in response.text, change
                assert not client.get("/jobs").json()["jobs"]
                assert not list((tmp_path / "cache").rglob("payload.*"))


def test_s3_backend_cli_requires_bearer_before_accessing_orders(tmp_path):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_hex(32)
    private = tmp_path / "service.json.private"
    private.write_text(json.dumps({"api_token": token,
        "reader": {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}}))
    with s3_https_fixture(tmp_path) as remote:
        path, digest = config_file(tmp_path, remote, approved_sources=[],
                                   schema_version="s3-production-service-v2", max_cache_bytes=1024**3)
        cmd = [sys.executable, "-B", "-m", "scripts.serve", "--host", "127.0.0.1", "--port", str(port),
               "--s3-config", str(path), "--s3-config-sha256", digest, "--jobs-dir", str(tmp_path / "jobs"),
               "--s3-backend-secrets", str(private)]
        with subprocess.Popen(cmd, env={**os.environ, "PYTHONUTF8": "1"},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as service:
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as api:
                    deadline = time.monotonic() + 45
                    while True:
                        assert service.poll() is None and time.monotonic() < deadline
                        try:
                            if api.get("/health").status_code == 200:
                                break
                        except httpx.TransportError:
                            time.sleep(.2)
                    assert api.get("/jobs").status_code == 401
                    assert api.post("/production-orders", json={}).status_code == 401
                    assert api.get("/docs", headers={"Authorization": "Bearer invalid"}).status_code == 401
                    assert api.get("/jobs", headers={"Authorization": "Bearer " + token}).status_code == 200
            finally:
                if service.poll() is None:
                    service.terminate()
                service.wait(timeout=15)
