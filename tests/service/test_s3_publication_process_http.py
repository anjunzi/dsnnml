"""Owned CLI processes and synthetic HTTPS S3; Linux HTTP acceptance only.

No existing service is stopped. Credentials, data, task store and output objects
belong to this test; the fixture is not MinIO/IAM/signature qualification.
"""

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event

import httpx
import onnx  # noqa: F401 -- preserve native import order

from tests.service.s3_https_fixture import s3_https_fixture


def output_config(root, storage):
    template = Path(__file__).resolve().parents[2] / "contracts/examples/s3-publication-service.json"
    raw = json.loads(template.read_text(encoding="utf-8"))
    raw["profile"].update(endpoint_url=storage.endpoint_url, bucket="test-bucket", ca_bundle=storage.ca_bundle)
    path = root / "output.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def owned_service(root, config, digest, *, name):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [sys.executable, "-B", "-m", "scripts.serve", "--host", "127.0.0.1", "--port", str(port),
               "--jobs-dir", str(root / "jobs"), "--s3-output-config", str(config),
               "--s3-output-config-sha256", digest, "--log-level", "warning"]
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                   "DSNNML_S3_OUTPUT_ACCESS_KEY": "synthetic", "DSNNML_S3_OUTPUT_SECRET_KEY": "synthetic-not-a-secret"}
    environment.pop("DSNNML_S3_OUTPUT_SESSION_TOKEN", None)
    log_path = root / (name + ".log")
    with log_path.open("xb") as log:
        # Popen.__exit__ can wait without a bound after the kill wait times out.
        # Keep cleanup explicit and limited to this owned synthetic service.
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=2) as client:
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        raise AssertionError("owned CLI startup failed; inspect " + log_path.name)
                    try:
                        response = client.get("/health")
                        if response.status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if time.monotonic() >= deadline:
                        raise AssertionError("owned CLI startup exceeded original 30s bound")
                    time.sleep(.1)
                yield process, client
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()  # Only the Popen-owned synthetic service.
                process.wait(timeout=10)
    assert b"synthetic-not-a-secret" not in log_path.read_bytes()


def test_output_cli_starts_with_independent_credentials_without_startup_upload(tmp_path):
    with s3_https_fixture(tmp_path) as storage:
        config, digest = output_config(tmp_path, storage)
        with owned_service(tmp_path, config, digest, name="startup") as (_, client):
            assert client.get("/production-orders").json()["orders"] == []
            assert client.get("/jobs").json()["jobs"] == []
            assert storage.requests == []
            assert storage.objects == {}


def test_owned_service_exits_across_two_publication_generations_then_http_retry_succeeds(tmp_path):
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from tests.service.test_cnn_api import _wait
    from tests.service.test_lstm_snapshot_api import _request

    body = _request(tmp_path)
    body.update(initialization_policy="fresh", device="cpu")
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    repository = ReadOnlyRunRepository(jobs / "control_plane.sqlite3")
    reached, release = Event(), Event()
    fault = {"suffix": "/objects/model_card.json"}
    process_evidence = []

    def lose_reply(key, _version):
        if key.endswith(fault["suffix"]):
            reached.set()
            assert release.wait(20), "owned test did not release its S3 reply window"
            return True
        return False

    with s3_https_fixture(tmp_path) as storage:
        config, digest = output_config(tmp_path, storage)
        storage.after_put = lose_reply
        try:
            with owned_service(tmp_path, config, digest, name="root-service") as (process, client):
                submitted = client.post("/production-orders", json=body)
                assert submitted.status_code == 202, submitted.text
                root_id = submitted.json()["job_id"]
                assert reached.wait(30), client.get(f"/jobs/{root_id}").text
                live = repository.get_run_with_order(root_id)["run"]
                assert live["status"] == "running"
                assert set(live["s3_publication"]["receipts"]) == {"model"}
                assert live["s3_publication_execution"]["state"] == "active"
                assert live["s3_publication_execution"]["owner"]["identity"]["pid"] == process.pid
                assert client.post(f"/jobs/{root_id}/retry", json={"idempotency_key": "still-live"}).status_code == 409
                root = jobs / root_id
                original = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in root.rglob("*") if p.is_file() and p.name != "status.json"}
                process.kill()
                exit_code = process.wait(timeout=10)
                assert exit_code != 0
                process_evidence.append(dict(run_id=root_id, pid=process.pid, exit_code=exit_code,
                                             active_binding=live["s3_publication_execution"]["binding"]))
                release.set()
            # No training input remains at the original URI. All descendants
            # must use the original accepted model/card, never the training path.
            (tmp_path / "windows.parquet").rename(tmp_path / "unavailable.parquet")
            reached.clear()
            release.clear()
            fault["suffix"] = "/manifest.json"
            with owned_service(tmp_path, config, digest, name="retry-service") as (process, client):
                failed = client.get(f"/jobs/{root_id}").json()
                assert failed["status"] == "failed", failed
                stopped_root = repository.get_run_with_order(root_id)
                assert stopped_root["run"]["s3_publication_settlement"]["stop_confirmed"] is True
                assert stopped_root["run"]["s3_publication_execution"]["outcome"] == "process_exit"
                storage.deny_prefix = "models/approved/"
                denied = client.post(f"/jobs/{root_id}/retry", json={"idempotency_key": "revoked-output"})
                assert denied.status_code == 409, denied.text
                assert len(client.get("/jobs").json()["jobs"]) == 1
                storage.deny_prefix = None
                model_path = root / "onnx/blackbox_step.onnx"
                model_bytes = model_path.read_bytes()
                try:
                    model_path.write_bytes(model_bytes + b"synthetic-corruption")
                    corrupt = client.post(f"/jobs/{root_id}/retry", json={"idempotency_key": "corrupt-source"})
                    assert corrupt.status_code == 409, corrupt.text
                    assert len(client.get("/jobs").json()["jobs"]) == 1
                finally:
                    model_path.write_bytes(model_bytes)  # Only this test's synthetic file.
                assert repository.get_run_with_order(root_id) == stopped_root
                retried = client.post(f"/jobs/{root_id}/retry", json={"idempotency_key": "generation-2"})
                assert retried.status_code == 202, retried.text
                child_id = retried.json()["job_id"]
                assert reached.wait(20), client.get(f"/jobs/{child_id}").text
                live = repository.get_run_with_order(child_id)["run"]
                assert live["status"] == "running" and live["attempt"] == 2
                assert set(live["s3_publication"]["receipts"]) == {"model", "model_card"}
                assert live["s3_publication_execution"]["state"] == "active"
                assert live["s3_publication_execution"]["owner"]["identity"]["pid"] == process.pid
                process.kill()
                exit_code = process.wait(timeout=10)
                assert exit_code != 0
                process_evidence.append(dict(run_id=child_id, pid=process.pid, exit_code=exit_code,
                                             active_binding=live["s3_publication_execution"]["binding"]))
                release.set()
            storage.after_put = None
            pinned_objects = dict(storage.objects)
            with owned_service(tmp_path, config, digest, name="final-service") as (_, client):
                failed_child = client.get(f"/jobs/{child_id}").json()
                assert failed_child["status"] == "failed", failed_child
                stopped_child = repository.get_run_with_order(child_id)
                assert stopped_child["run"]["s3_publication_settlement"]["stop_confirmed"] is True
                assert stopped_child["run"]["s3_publication_execution"]["outcome"] == "process_exit"
                retried = client.post(f"/jobs/{child_id}/retry", json={"idempotency_key": "generation-3"})
                assert retried.status_code == 202, retried.text
                final_id = retried.json()["job_id"]
                completed = _wait(client, final_id, timeout=30)
                assert completed["status"] == "succeeded", completed
                assert completed["attempt"] == 3 and completed["publication"]["source_run_id"] == root_id
                assert completed["acceptance"] == failed["acceptance"]
                assert set(completed["publication"]["objects"]) == {"model", "model_card", "manifest"}
                assert repository.get_run_with_order(root_id) == stopped_root
                assert repository.get_run_with_order(child_id) == stopped_child
                assert {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in original} == original
                assert storage.objects == pinned_objects and len(storage.objects) == 3
                assert sum(method == "PUT" and key.endswith("model.onnx") for method, key, _ in storage.requests) == 1
                assert not (jobs / child_id / "onnx").exists() and not (jobs / final_id / "onnx").exists()
                replay = client.post(f"/jobs/{child_id}/retry", json={"idempotency_key": "generation-3"})
                assert replay.status_code == 202 and replay.json()["idempotent_replay"] is True, replay.text
                (tmp_path / "process-exit-evidence.json").write_text(json.dumps({
                    "owned_processes": process_evidence, "original_artifact_hashes": original,
                    "original_run_id": root_id, "middle_run_id": child_id, "final_run_id": final_id,
                    "final_publication": completed["publication"], "original_input_unavailable": True,
                    "real_minio": False, "training_epochs": 1,
                    "revoked_output_refused": True, "corrupt_source_refused": True,
                }, indent=2), encoding="utf-8")
        finally:
            release.set()
