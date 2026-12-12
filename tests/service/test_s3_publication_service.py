"""Service-owned publication retries; fake SDK only, real SQLite and workers."""

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from dsnnml.service.job_manager import JobManager
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_upload import publish
from tests.service.test_s3_publication_receipts import DuringRead, add_read
from tests.service.test_s3_publication_retry import failed_root, remaining_upload
from tests.service.test_s3_publication_settlement import accepted_source, reread


def forbidden_runner(_):
    raise AssertionError("publication retry must not enter training or export")


SERVE_VALIDATION_PROBE = """
import runpy
import socket
import uvicorn
def forbidden(*args, **kwargs):
    raise AssertionError('negative startup probe must not connect or listen')
socket.socket.connect = forbidden
socket.create_connection = forbidden
uvicorn.run = forbidden
runpy.run_module('scripts.serve', run_name='__main__')
"""


def test_manager_retries_publication_without_training_and_replays_same_run(tmp_path):
    from dsnnml.service.s3_publication_service import S3PublicationService

    repository, config, source, sdk = accepted_source(tmp_path)
    original = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        with_manager = JobManager(tmp_path, runner=forbidden_runner,
                                  s3_outputs=S3PublicationService(config, store))
        try:
            add_read(stub, base + "/objects/model.onnx")
            payload = remaining_upload(stub, before, base, source)
            reread(stub, base, payload, source)
            pending, replayed = with_manager.retry("source-run", idempotency_key="publish-1")
            assert replayed is False
            with_manager.shutdown()
            result = with_manager.get(pending["job_id"])
            assert result["status"] == "succeeded", result
            assert result["s3_publication_settlement"]["stop_confirmed"] is True
            assert with_manager.list()[-1]["job_id"] == pending["job_id"]
            add_read(stub, base + "/objects/model.onnx")
            replay, replayed = with_manager.retry("source-run", idempotency_key="publish-1")
            assert replayed is True and replay == result
            stub.assert_no_pending_responses()
        finally:
            with_manager.shutdown()
    assert repository.get_run_with_order("source-run") == before
    assert {name: (source / name).read_bytes() for name in original} == original
    assert not (tmp_path / pending["job_id"] / "onnx").exists()


def test_manager_queued_publication_cancel_preserves_source_and_has_no_put(tmp_path):
    from dsnnml.service.s3_publication_service import S3PublicationService

    repository, config, source, sdk = accepted_source(tmp_path)
    release = Event()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        _, base = failed_root(stub, repository, config, store)
        manager = JobManager(tmp_path, runner=forbidden_runner, s3_outputs=S3PublicationService(config, store))
        try:
            blocker = manager._pool.submit(release.wait, 15)
            add_read(stub, base + "/objects/model.onnx")
            pending, _ = manager.retry("source-run", idempotency_key="cancel-1")
            result = manager.cancel(pending["job_id"], reason="synthetic queued cancel")
            assert result["status"] == "canceled", result
            assert result["s3_publication_settlement"]["stop_confirmed"] is False
            assert "s3_publication_execution" not in result
            assert (source / "step.onnx").read_bytes() == b"abc"
            assert not (source / "_incomplete").exists()
            stub.assert_no_pending_responses()
        finally:
            release.set()
            manager.shutdown()
            blocker.result(timeout=5)


def test_manager_without_output_configuration_refuses_publication_retry(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        failed_root(stub, repository, config, store)
        manager = JobManager(tmp_path, runner=forbidden_runner)
        try:
            with pytest.raises(ValueError, match="publication"):
                manager.retry("source-run")
            assert len(repository.list_runs()) == 1
            stub.assert_no_pending_responses()
        finally:
            manager.shutdown()


def test_restart_closes_unsettled_publisher_without_credentials_or_quarantine(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises(RuntimeError):
            publish(repository, expected=repository.get_run_with_order("source-run"), config=config, store=store)
        manager = JobManager(tmp_path, runner=forbidden_runner)
        try:
            result = manager.get("source-run")
            assert result["status"] == "failed"
            assert result["s3_publication_settlement"]["stop_confirmed"] is True
            assert (source / "step.onnx").read_bytes() == b"abc"
            assert not (source / "_incomplete").exists()
            stub.assert_no_pending_responses()
        finally:
            manager.shutdown()


def test_queue_rejection_closes_unused_gate_and_later_retry_does_not_train(tmp_path):
    from dsnnml.service.s3_publication_service import S3PublicationService

    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        manager = JobManager(tmp_path, runner=forbidden_runner, s3_outputs=S3PublicationService(config, store))
        manager.shutdown()
        add_read(stub, base + "/objects/model.onnx")
        with pytest.raises(RuntimeError, match="shutdown"):
            manager.retry("source-run", idempotency_key="queue-fail")
        failed = next(r for r in repository.list_runs() if r["job_id"] != "source-run")
        assert failed["status"] == "failed"
        assert failed["s3_publication_settlement"]["execution_checksum"] is None
        manager = JobManager(tmp_path, runner=forbidden_runner, s3_outputs=S3PublicationService(config, store))
        try:
            add_read(stub, base + "/objects/model.onnx")
            payload = remaining_upload(stub, before, base, source)
            reread(stub, base, payload, source)
            pending, _ = manager.retry(failed["job_id"], idempotency_key="after-queue-fail")
            manager.shutdown()
            result = manager.get(pending["job_id"])
            assert result["status"] == "succeeded", result
            assert result["attempt"] == 3
            stub.assert_no_pending_responses()
        finally:
            manager.shutdown()


def test_readonly_retry_preview_never_enters_training_checks_or_mutates_publication(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, _ = failed_root(stub, repository, config, store)
        manager = JobManager(tmp_path, runner=forbidden_runner)
        try:
            report = manager.validate_retry("source-run", idempotency_key="preview")
            assert report["eligible"] is False
            assert report["issues"][0]["code"] == "S3_PUBLICATION_RETRY_RECHECK_REQUIRED"
            assert "checkpoint_integrity" not in report["pending_checks"]
            assert repository.get_run_with_order("source-run") == before
            stub.assert_no_pending_responses()
        finally:
            manager.shutdown()


def test_restart_does_not_grant_retry_while_original_publisher_is_still_live(tmp_path):
    from dsnnml.service.s3_publication_service import S3PublicationService

    repository, config, source, sdk = accepted_source(tmp_path)
    entered, release = Event(), Event()

    def own():
        with repository.publication_execution(expected=repository.get_run_with_order("source-run"), config=config):
            entered.set()
            assert release.wait(15)

    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store, ThreadPoolExecutor(1) as pool:
        worker = pool.submit(own)
        manager = None
        try:
            assert entered.wait(10)
            manager = JobManager(tmp_path, runner=forbidden_runner, s3_outputs=S3PublicationService(config, store))
            observed = manager.get("source-run")
            assert observed["status"] == "failed"
            assert observed["s3_publication_settlement"]["stop_confirmed"] is False
            with pytest.raises(ValueError, match="publication"):
                manager.retry("source-run", idempotency_key="live-owner")
            assert len(repository.list_runs()) == 1
            assert (source / "step.onnx").read_bytes() == b"abc"
            stub.assert_no_pending_responses()
        finally:
            release.set()
            worker.result(timeout=10)
            if manager is not None:
                manager.shutdown()


def test_service_rejects_mismatched_output_profile_and_process_manager(tmp_path):
    from dataclasses import replace

    from dsnnml.service.s3_publication_service import S3PublicationService

    _, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(ValueError, match="publication"):
            S3PublicationService(replace(config, profile=replace(config.profile, name="other-output")), store)
        with pytest.raises(ValueError, match="publication"):
            JobManager(tmp_path / "unused", runner=forbidden_runner, execution_mode="process",
                       s3_outputs=S3PublicationService(config, store))
        assert not (tmp_path / "unused").exists()
        stub.assert_no_pending_responses()


def test_cancel_during_active_readback_preserves_receipts_and_original_files(tmp_path):
    from dsnnml.service.s3_publication_service import S3PublicationService

    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        manager = JobManager(tmp_path, runner=forbidden_runner, s3_outputs=S3PublicationService(config, store))
        try:
            job_id = "retry-" + hashlib.sha256(b"source-run\0active-cancel").hexdigest()[:20]
            key = base + "/objects/model.onnx"
            add_read(stub, key)  # reservation
            add_read(stub, key)  # queued source recheck
            observations = []

            def cancel():
                observations.append(manager.cancel(job_id, reason="synthetic active readback"))

            stub.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": 3,
                              "Body": StreamingBody(DuringRead(b"abc", cancel), 3)},
                              {"Bucket": "algorithm-test", "Key": key, "VersionId": "fixed-v1"})
            pending, _ = manager.retry("source-run", idempotency_key="active-cancel")
            manager.shutdown()
            result = manager.get(pending["job_id"])
            assert observations[0]["status"] == "canceling"
            assert result["status"] == "canceled", result
            assert result["s3_publication_settlement"]["stop_confirmed"] is True
            assert result["s3_publication_retry"]["phase"] == "started"
            assert result["s3_publication"]["receipts"] == before["run"]["s3_publication"]["receipts"]
            assert repository.get_run_with_order("source-run") == before
            assert (source / "step.onnx").read_bytes() == b"abc"
            assert not (source / "_incomplete").exists()
            stub.assert_no_pending_responses()
        finally:
            manager.shutdown()


@pytest.mark.parametrize("fault", ["unpaired", "public_host", "process", "missing_credentials"])
def test_serve_output_configuration_fails_closed_before_task_creation(tmp_path, fault):
    config = Path(__file__).resolve().parents[2] / "contracts/examples/s3-publication-service.json"
    # Execute the actual CLI parser but fail if a broken gate reaches network
    # or serving. Never open a public listener to test public-host rejection.
    command = [sys.executable, "-B", "-c", SERVE_VALIDATION_PROBE, "--s3-output-config", str(config),
               "--jobs-dir", str(tmp_path / "unused-jobs")]
    if fault != "unpaired":
        command += ["--s3-output-config-sha256", hashlib.sha256(config.read_bytes()).hexdigest()]
    if fault != "public_host":
        command += ["--host", "127.0.0.1"]
    if fault == "process":
        command += ["--execution-mode", "process"]
    environment = os.environ.copy()
    for name in ("DSNNML_S3_OUTPUT_ACCESS_KEY", "DSNNML_S3_OUTPUT_SECRET_KEY", "DSNNML_S3_OUTPUT_SESSION_TOKEN"):
        environment.pop(name, None)
    if fault != "missing_credentials":
        environment.update(DSNNML_S3_OUTPUT_ACCESS_KEY="synthetic-test-only",
                           DSNNML_S3_OUTPUT_SECRET_KEY="synthetic-not-a-secret")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["PYTHONIOENCODING"] = "utf-8"
    result = subprocess.run(command, capture_output=True, env=environment, timeout=30)
    assert result.returncode == 2
    expected = {
        "unpaired": "S3_OUTPUT：--s3-output-config与--s3-output-config-sha256必须同时提供",
        "public_host": "S3首版启动入口要求--host 127.0.0.1、thread和绝对--jobs-dir",
        "process": "S3首版启动入口要求--host 127.0.0.1、thread和绝对--jobs-dir",
        "missing_credentials": "S3_OUTPUT_CONFIG_REJECTED：输出配置或独立凭据不可用",
    }
    assert expected[fault] in result.stderr.decode("utf-8")
    assert b"unrecognized arguments" not in result.stderr
    assert not (tmp_path / "unused-jobs").exists()
