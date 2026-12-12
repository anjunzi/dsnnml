"""Maintainer configuration uses the same storage and HTTP seams, not downloads on startup."""

import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import httpx
import pytest

from dsnnml.service.s3_service_config import S3ConfigurationError, load_s3_config
from tests.service.s3_https_fixture import s3_https_fixture
from tests.service.test_s3_artifact_store import ABC_SHA, INPUT_URI, profile


def config_file(tmp_path, fixture, **changes):
    raw = {
        "schema_version": "s3-production-service-v1",
        "profile": asdict(profile(endpoint_url=fixture.endpoint_url, ca_bundle=fixture.ca_bundle,
                                  write_prefixes=())),
        "cache_root": str(tmp_path / "cache"),
        "approved_sources": [{"artifact": {"artifact_id": "approved", "uri": INPUT_URI,
            "kind": "dataset", "format": "parquet", "version": "v1", "checksum": ABC_SHA}, "size_bytes": 3}],
        **changes,
    }
    path = tmp_path / "service.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def test_pinned_configuration_requires_explicit_preparation_before_readonly_start(tmp_path):
    credentials = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}
    with s3_https_fixture(tmp_path) as fixture:
        fixture.seed("data/input.bin", b"abc", "v1")
        path, digest = config_file(tmp_path, fixture)
        config = load_s3_config(path, sha256=digest)
        assert not (tmp_path / "cache").exists() and not fixture.requests
        with pytest.raises(S3ConfigurationError):
            with config.open_inputs(**credentials):
                pass
        assert not (tmp_path / "cache").exists()
        with config.open_inputs(prepare=True, **credentials) as inputs:
            assert inputs.materializer.root == tmp_path / "cache"
        before = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        with load_s3_config(path, sha256=digest).open_inputs(**credentials):
            pass
        assert {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()} == before


def test_cli_check_never_prepares_and_explicit_prepare_preserves_pinned_source(tmp_path):
    with s3_https_fixture(tmp_path) as fixture:
        fixture.seed("data/input.bin", b"abc", "v1")
        path, digest = config_file(tmp_path, fixture)
        environment = {**os.environ, "DSNNML_S3_ACCESS_KEY": "synthetic",
                       "DSNNML_S3_SECRET_KEY": "synthetic-not-a-secret"}
        environment.pop("DSNNML_S3_SESSION_TOKEN", None)

        def run(mode):
            return subprocess.run([sys.executable, "-B", "-m", "scripts.s3_inputs", mode,
                "--config", str(path), "--config-sha256", digest], env=environment,
                capture_output=True, text=True, timeout=30)

        refused = run("check")
        assert refused.returncode == 2
        assert not (tmp_path / "cache").exists()
        prepared = run("prepare")
        assert prepared.returncode == 0, prepared.stderr
        checked = run("check")
        assert checked.returncode == 0, checked.stderr
        report = json.loads(checked.stdout)
        assert report["config_sha256"] == digest and report["approved_sources"] == 1
        assert report["download_allowed"] is False
        assert all("synthetic-not-a-secret" not in item.stdout + item.stderr for item in (refused, prepared, checked))


def test_existing_server_entry_starts_only_with_verified_prepared_inputs(tmp_path):
    with s3_https_fixture(tmp_path) as fixture:
        fixture.seed("data/input.bin", b"abc", "v1")
        path, digest = config_file(tmp_path, fixture)
        config = load_s3_config(path, sha256=digest)
        credentials = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}
        environment = {**os.environ, "DSNNML_S3_ACCESS_KEY": "synthetic",
                       "DSNNML_S3_SECRET_KEY": "synthetic-not-a-secret"}
        environment.pop("DSNNML_S3_SESSION_TOKEN", None)
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        command = [sys.executable, "-B", "-m", "scripts.serve", "--host", "127.0.0.1", "--port", str(port),
                   "--jobs-dir", str(tmp_path / "jobs"), "--s3-config", str(path), "--s3-config-sha256", digest]
        refused = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=30)
        assert refused.returncode == 2 and not (tmp_path / "jobs").exists()
        with config.open_inputs(prepare=True, **credentials):
            pass
        process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True)
        try:
            with httpx.Client(trust_env=False, timeout=.5) as client:
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        _, error = process.communicate(timeout=5)
                        raise AssertionError("owned test server exited: " + error)
                    try:
                        response = client.get(f"http://127.0.0.1:{port}/production-orders")
                        if response.status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if time.monotonic() > deadline:
                        raise AssertionError("owned loopback server did not start")
                    time.sleep(.1)
                assert response.json()["orders"] == []
        finally:
            try:
                if process.poll() is None:
                    process.terminate()  # This test started this idle process; no training was submitted.
                try:
                    stdout, stderr = process.communicate(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()  # Only this test's Popen handle; never a recovery receipt.
                    stdout, stderr = process.communicate(timeout=5)
            finally:
                # Avoid Popen.__exit__'s unbounded wait, including if kill times out.
                process.stdout.close()
                process.stderr.close()
        assert "synthetic-not-a-secret" not in stdout + stderr


@pytest.mark.parametrize("fault", ["digest", "extra-secret", "write-scope", "relative-cache", "null-version",
                                   "duplicate-key", "nan", "too-many", "size-bool", "out-of-prefix"])
def test_unapproved_or_unsafe_configuration_is_rejected_without_network_or_files(tmp_path, fault):
    with s3_https_fixture(tmp_path) as fixture:
        path, digest = config_file(tmp_path, fixture)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if fault == "extra-secret":
            raw["secret_key"] = "must-not-be-echoed"
        elif fault == "write-scope":
            raw["profile"]["write_prefixes"] = ["data/"]
        elif fault == "relative-cache":
            raw["cache_root"] = "relative-cache"
        elif fault == "null-version":
            raw["approved_sources"][0]["artifact"]["uri"] = INPUT_URI.replace("v1", "null")
        elif fault == "size-bool":
            raw["approved_sources"][0]["size_bytes"] = True
        elif fault == "out-of-prefix":
            raw["profile"]["read_prefixes"] = ["other/"]
        elif fault == "nan":
            raw["approved_sources"][0]["artifact"]["metadata"] = {"bad": float("nan")}
        elif fault == "too-many":
            raw["approved_sources"] *= 33
        payload = json.dumps(raw)
        if fault == "duplicate-key":
            payload = payload[:-1] + ', "schema_version":"s3-production-service-v1"}'
        path.write_text(payload, encoding="utf-8")
        digest = "0" * 64 if fault == "digest" else hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(S3ConfigurationError) as caught:
            load_s3_config(path, sha256=digest)
        assert "must-not-be-echoed" not in str(caught.value)
        assert not (tmp_path / "cache").exists() and not fixture.requests


def test_generic_acceptance_entry_uses_pinned_config_and_original_s3_http_request(tmp_path):
    from scripts.s3_production_acceptance import verify_production_input
    from tests.service.test_s3_production_inputs import approved_input

    with approved_input(tmp_path) as (request, _, _, materializer):
        payload = {"schema_version": "s3-production-service-v1", "profile": asdict(materializer.store.profile),
                   "cache_root": str(materializer.root), "approved_sources": [{
                       "artifact": request["data_bindings"]["network.training_data"],
                       "size_bytes": next(materializer.root.rglob("payload.parquet")).stat().st_size}]}
        payload["profile"]["write_prefixes"] = []
        path = tmp_path / "bound-service.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        config = load_s3_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        result = verify_production_input(config, request, tmp_path / "http", credentials={
            "access_key": "synthetic", "secret_key": "synthetic-not-a-secret"})
        assert result["status"] == "passed" and result["training_epochs"] == 1
        assert result["direct_s3_http_input"] and result["reopen_idempotency_verified"]
        assert not result["remote_recovery_qualified"]


def test_maintainer_schema_describes_valid_config_but_rejects_embedded_credentials(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "contracts/s3-production-service.schema.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    with s3_https_fixture(tmp_path) as fixture:
        path, digest = config_file(tmp_path, fixture)
        raw = json.loads(path.read_bytes())
        validator.validate(raw)
        load_s3_config(path, sha256=digest)
        raw["profile"]["secret_key"] = "never-a-config-field"
        assert not validator.is_valid(raw)


@pytest.mark.parametrize("fault", ["missing-digest", "public-host", "process", "overlapping-jobs"])
def test_s3_server_rejects_unsafe_launch_before_creating_tasks(tmp_path, fault):
    with s3_https_fixture(tmp_path) as fixture:
        fixture.seed("data/input.bin", b"abc", "v1")
        path, digest = config_file(tmp_path, fixture)
        credentials = {"access_key": "synthetic", "secret_key": "synthetic-not-a-secret"}
        # Every non-target precondition is valid: wrong host/mode/placement must
        # not pass merely because credentials or the private copy were absent.
        with load_s3_config(path, sha256=digest).open_inputs(prepare=True, **credentials):
            pass
        environment = {**os.environ, "DSNNML_S3_ACCESS_KEY": credentials["access_key"],
                       "DSNNML_S3_SECRET_KEY": credentials["secret_key"], "PYTHONIOENCODING": "utf-8"}
        environment.pop("DSNNML_S3_SESSION_TOKEN", None)
        requests_before = list(fixture.requests)
        cache_before = {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        jobs = tmp_path / "cache/jobs" if fault == "overlapping-jobs" else tmp_path / "jobs"
        command = [sys.executable, "-B", "-m", "scripts.serve", "--s3-config", str(path),
                   "--jobs-dir", str(jobs), "--host", "0.0.0.0" if fault == "public-host" else "127.0.0.1"]
        if fault != "missing-digest":
            command += ["--s3-config-sha256", digest]
        if fault == "process":
            command += ["--execution-mode", "process"]
        result = subprocess.run(command, env=environment, capture_output=True, text=True, encoding="utf-8", timeout=15)
        assert result.returncode == 2 and not jobs.exists()
        expected = {"missing-digest": "--s3-config与--s3-config-sha256必须同时提供",
                    "public-host": "S3首版启动入口要求", "process": "S3首版启动入口要求",
                    "overlapping-jobs": "S3_INPUT_CONFIG_REJECTED"}[fault]
        assert expected in result.stderr
        assert fixture.requests == requests_before
        assert cache_before == {p: p.read_bytes() for p in (tmp_path / "cache").rglob("*") if p.is_file()}
        assert credentials["secret_key"] not in result.stdout + result.stderr
