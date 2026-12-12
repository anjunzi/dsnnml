"""Explicit real MinIO output + LSTM HTTP acceptance, never pytest collection.

One local CPU epoch. Revoke only the new publisher after a real card commit,
lose its SDK reply, then recover through a separate actual serve CLI process.
"""

import hashlib
import os
import socket
import subprocess
import sys
import time
from contextlib import closing, contextmanager

import httpx
import onnx  # noqa: F401 -- qualified native import order
from botocore.exceptions import ConnectionClosedError
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_service import S3PublicationService
from scripts.verify_minio_publication import ENDPOINT, inventory, revoke, sdk
from tests.service.http_acceptance_support import wait_for_job as _wait
from tests.service.lstm_acceptance_support import snapshot_request as _request
from tests.service.s3_socket_acceptance import checked_log


def preserved(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file() and p.name != "status.json"}


@contextmanager
def publication_api(output, config_path, digest, credentials):
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "DSNNML_S3_OUTPUT_ACCESS_KEY": credentials["access_key"],
        "DSNNML_S3_OUTPUT_SECRET_KEY": credentials["secret_key"],
        "DSNNML_S3_OUTPUT_SESSION_TOKEN": credentials["session_token"]}
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [sys.executable, "-B", "-m", "scripts.serve", "--host", "127.0.0.1", "--port", str(port),
        "--jobs-dir", str(output / "jobs"), "--s3-output-config", str(config_path),
        "--s3-output-config-sha256", digest, "--log-level", "warning"]
    log_path = output / "retry-service.log"
    with checked_log(log_path, credentials) as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as api:
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        raise AssertionError("owned output CLI exited before readiness")
                    try:
                        if api.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if time.monotonic() >= deadline:
                        raise AssertionError("owned output CLI exceeded original startup budget")
                    time.sleep(.1)
                yield api
                assert all(j["status"] in {"succeeded", "failed", "canceled"}
                           for j in api.get("/jobs").json()["jobs"])
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def verify_http(*, output, config, config_path, common, writer, replacement, tag, owner):
    if sys.platform != "linux":
        raise ValueError("Linux only; WIN01 Windows normal HTTP remains pending")
    jobs = output / "jobs"
    body = _request(output)
    body.update(initialization_policy="fresh", device="cpu", idempotency_key="real-output-root")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    committed = []
    checks = []
    with closing(sdk(common, writer)) as client:
        # No trainer/Run/repository mocks: the only fault is at the external SDK
        # response boundary, following a real successful server-side card PUT.
        def lose_card_reply(model, parsed, context, **_):
            key = context.get("s3_redirect", {}).get("params", {}).get("Key", "")
            if model.name == "PutObject" and key.endswith("/model_card.json") and not committed:
                assert parsed.get("VersionId"), "card PUT did not commit"
                committed.append(dict(key=key, version_id=parsed["VersionId"]))
                revoke(config.profile, writer, tag)
                raise ConnectionClosedError(endpoint_url=ENDPOINT)

        client.meta.events.register("after-call.s3.PutObject", lose_card_reply)
        outputs = S3PublicationService(config, S3RemoteArtifactStore(config.profile, client=client))
        with TestClient(create_app(jobs_dir=jobs, runner=runner, s3_outputs=outputs)) as api:
            response = api.post("/production-orders/validate", json=body)
            assert response.status_code == 200, response.text
            response = api.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            root = response.json()["job_id"]
            failed = _wait(api, root)
            assert committed and failed["status"] == "failed", failed
            assert failed["publication"]["status"] == "failed"
            assert set(failed["publication"]["objects"]) == {"model"}
            before = preserved(jobs / root)
            assert any("checkpoint" in name or "snapshot" in name for name in before)
            denied = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "revoked-output"})
            assert denied.status_code == 409, denied.text
            assert len(api.get("/jobs").json()["jobs"]) == 1
            assert preserved(jobs / root) == before
            checks.append("real_card_put_then_self_revocation_closes_failed_run_with_model_receipt_only")
            checks.append("revoked_output_http_retry_refused_no_new_run_or_source_mutation")
        client.meta.events.unregister("after-call.s3.PutObject", lose_card_reply)
    partial = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
    assert len(partial) == 2 and any(r[0] == committed[0]["key"] and r[1] == committed[0]["version_id"] for r in partial)
    (output / "windows.parquet").rename(output / "unavailable.parquet")
    with publication_api(output, config_path, config.sha256, replacement) as api:
        retry = api.post(f"/jobs/{root}/retry", json={"idempotency_key": "only-publication"})
        assert retry.status_code == 202, retry.text
        child = retry.json()["job_id"]
        succeeded = _wait(api, child)
        assert succeeded["status"] == "succeeded", succeeded
        assert succeeded["publication"]["publication_only"] is True
        assert succeeded["publication"]["source_run_id"] == root
        assert set(succeeded["publication"]["objects"]) == {"model", "model_card", "manifest"}
        assert succeeded["acceptance"] == failed["acceptance"] and succeeded["summary"] == failed["summary"]
        assert api.post(f"/jobs/{root}/retry", json={"idempotency_key": "only-publication"}).json()["job_id"] == child
        assert len(api.get("/jobs").json()["jobs"]) == 2
        assert api.get(f"/jobs/{root}").json() == failed
        assert preserved(jobs / root) == before and not (jobs / child / "onnx").exists()
        for route in ("/jobs", "/production-orders", "/production-orders/" + succeeded["order_id"]):
            response = api.get(route)
            assert response.status_code == 200
            assert all(value not in response.text for value in [*writer.values(), *replacement.values(), "intent_json"])
        with S3RemoteArtifactStore.connect(config.profile, **replacement) as store:
            for role, receipt in succeeded["publication"]["objects"].items():
                with store.open_reader(receipt["uri"]) as stream:
                    payload = stream.read()
                assert "sha256:" + hashlib.sha256(payload).hexdigest() == receipt["checksum"]
                assert len(payload) == receipt["size_bytes"]
                if role == "model_card":
                    assert payload == (jobs / root / "card.json").read_bytes()
        final_rows = [r for r in inventory(owner) if r[0].startswith(config.profile.write_prefixes[0])]
        assert len(final_rows) == 3 and all(row in final_rows for row in partial)
        checks.append("real_serve_http_new_run_only_publishes_with_original_input_unavailable")
        checks.append("partial_versions_and_original_card_model_checkpoints_preserved_no_reexport")
        checks.append("three_fixed_receipts_full_read_hash_size_and_idempotency_verified")
    return dict(checks=checks, root_job_id=root, retry_job_id=child, training_executed=True, training_epochs=1,
        retry_training_executed=False, algorithm_http_verified=True, http_transport="root_TestClient_retry_real_loopback_CLI",
        failed_run=failed, succeeded_run=succeeded, original_files=before, committed_card=committed[0])
