"""Explicit synthetic MinIO queue revocation; no bucket/user/global policy changes."""

import argparse
import base64
import hashlib
import json
import re
import ssl
import threading
from copy import deepcopy
from pathlib import Path

import httpx
import onnx  # noqa: F401 -- qualified native import order
from botocore.auth import S3SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from scripts.s3_production_acceptance import ROOT
from scripts.verify_minio_production_inputs import verify
from tests.service.minio_recovery_acceptance import files
from tests.service.s3_socket_acceptance import socket_api
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_retry import _registry


def revoke_own_type(profile, credentials, tag):
    """MinIO self-revoke infers ONLY this session's unique tokenRevokeType.

    Deliberately omit user, fullRevoke and explicit tokenRevokeType parameters.
    No root credential is received or required here.
    """
    assert profile.endpoint_url == "https://127.0.0.1:19443"
    assert re.fullmatch(r"dsnnml-queue-[0-9a-f]{32}", tag)
    payload = credentials["session_token"].split(".")[1]
    claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    assert claims.get("tokenRevokeType") == tag
    request = AWSRequest(method="POST", url=profile.endpoint_url + "/minio/admin/v3/revoke-tokens/builtin", data=b"")
    S3SigV4Auth(Credentials(credentials["access_key"], credentials["secret_key"], credentials["session_token"]),
               "s3", profile.region).add_auth(request)
    with httpx.Client(verify=ssl.create_default_context(cafile=profile.ca_bundle), trust_env=False,
                      timeout=5, follow_redirects=False) as client:
        response = client.post(request.url, headers=dict(request.headers), content=b"")
        assert response.status_code == 204, "scoped test-session self-revocation failed"


def verify_queue(config, request, output, *, credentials, replacement_credentials, revocation_tag):
    output.mkdir()
    report = {"status": "failed", "checks": [], "http_transport": "queue_TestClient_recovery_real_loopback_serve",
              "production_approved": False, "revocation_type": revocation_tag,
              "global_revocation": False, "bucket_policy_changed": False, "max_epochs_per_run": 2}
    try:
        request = deepcopy(request)
        request["idempotency_key"] = "queued-minio-root"
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        backend = NodeExecutionBackendRegistry()
        backend.register(NodeProcessExecutionBackend(_registry))
        jobs = output / "jobs"
        with config.open_inputs(**credentials) as inputs:
            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs,
                                      runner=DefaultJobRunner(execution_backends=backend))) as api:
                response = api.post("/production-orders", json=request)
                assert response.status_code == 202, "synthetic root refused"
                source = response.json()["job_id"]
                assert terminal(api, source)["status"] == "failed"
            preserved, cached = files(jobs / source), files(config.cache_root)
            entered, release = threading.Event(), threading.Event()
            calls = []

            def blocker(context):
                calls.append(context.job_id)
                entered.set()
                assert release.wait(15), "owned queue gate was not released"
                return {}

            with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs, runner=blocker)) as api:
                try:
                    local = deepcopy(request)
                    local["idempotency_key"] = "queued-minio-local-blocker"
                    local["data_bindings"]["network.training_data"]["uri"] = (
                        ROOT / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet").as_uri()
                    response = api.post("/production-orders", json=local)
                    assert response.status_code == 202 and entered.wait(10)
                    blocker_id = response.json()["job_id"]
                    response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "queued-minio-retry"})
                    assert response.status_code == 202, "valid queue submission refused"
                    queued = response.json()["job_id"]
                    assert api.get(f"/jobs/{queued}").json()["status"] == "pending"
                    revoke_own_type(config.profile, credentials, revocation_tag)
                    report["checks"].append("unique_reader_type_revoked_after_202_and_pending")
                    # Same credentials genuinely fail at the storage boundary;
                    # the independent replacement session still reads exact bytes.
                    uri = request["data_bindings"]["network.training_data"]["uri"]
                    with S3RemoteArtifactStore.connect(config.profile, **credentials) as store:
                        try:
                            with store.open_reader(uri):
                                pass
                        except S3ArtifactStoreError:
                            pass
                        else:
                            raise AssertionError("revoked session still reads the pinned object")
                    with S3RemoteArtifactStore.connect(config.profile, **replacement_credentials) as store:
                        with store.open_reader(uri) as reader:
                            content = reader.read()
                    assert "sha256:" + hashlib.sha256(content).hexdigest() == config.sources[0][0].checksum
                    report["checks"].append("revoked_reader_refused_independent_reader_still_reads_same_version")
                finally:
                    release.set()
                result = terminal(api, queued)
                assert result["status"] == "failed", "revoked queue ran"
                assert calls == [blocker_id], "revoked retry entered the computation runner"
                assert not [e for e in api.get(f"/jobs/{queued}/events").json() if e["event"] == "epoch"]
                assert len(api.get("/jobs").json()["jobs"]) == 3
                report["checks"].append("queued_retry_failed_before_computation_no_epoch")
        assert files(jobs / source) == preserved and files(config.cache_root) == cached
        with socket_api(output.parent / "service.json", config.sha256, jobs, output / "serve.log",
                        credentials=replacement_credentials, source_job_id=source) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "explicit-new-reader-recovery"})
            assert response.status_code == 202, "explicit reauthorized recovery refused"
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded"
            assert result["summary"]["resumed_from_epoch"] == 1
            assert result["summary"]["resume_source_job_id"] == source
            assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"] == [2]
            assert api.get(f"/jobs/{queued}").json()["status"] == "failed"
            assert api.get(f"/jobs/{target}/model").status_code == 200
            report["checks"].append("explicit_new_reader_network_retry_only_epoch2_old_failed_run_unchanged")
        assert files(jobs / source) == preserved and files(config.cache_root) == cached
        report.update(status="passed", source_job_id=source, queued_job_id=queued, retry_job_id=target,
                      source_files_sha256=preserved)
    finally:
        with (output / "acceptance.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--expected-image", required=True)
    parser.add_argument("--run-minimal-cpu", required=True, action="store_true")
    parser.add_argument("--revoke-test-session", required=True, action="store_true")
    args = parser.parse_args()
    try:
        result = verify(config_root=args.config_root.resolve(), output=args.output.resolve(),
                        prefix=args.prefix, expected_image=args.expected_image, queue_verifier=verify_queue)
    except Exception:
        print("Owned MinIO queue acceptance failed; preserve evidence; no credential fallback.")
        raise SystemExit(1) from None
    print(json.dumps({"status": result["status"], "queue": result["queue"]["checks"]}))


if __name__ == "__main__":
    main()
