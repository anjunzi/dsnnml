"""Public verifier report on external failures; no real Docker/S3 access."""

import base64
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest
from botocore.exceptions import ClientError


class Events:
    def __init__(self):
        self.handlers = {}

    def register(self, name, handler):
        self.handlers[name] = handler

    def unregister(self, name, handler):
        self.handlers.pop(name)


class ExternalSDK:
    """External SDK seam: STS succeeds; all publishing is denied."""

    def __init__(self, fail_before_training):
        self.fail_before_training = fail_before_training
        self.meta = SimpleNamespace(events=Events())

    def close(self):
        pass

    def get_bucket_versioning(self, **request):
        if self.fail_before_training:
            raise ConnectionError("synthetic external service unavailable")
        return {"Status": "Enabled"}

    def get_bucket_lifecycle_configuration(self, **request):
        return {"Rules": []}

    def get_paginator(self, name):
        assert name == "list_object_versions"
        return SimpleNamespace(paginate=lambda **request: [{"Versions": []}])

    def assume_role(self, **request):
        params = {"body": {}}
        for handler in self.meta.events.handlers.values():
            handler(params)
        payload = base64.urlsafe_b64encode(json.dumps({
            "tokenRevokeType": params["body"].get("TokenRevokeType")}).encode()).decode().rstrip("=")
        return {"Credentials": {"AccessKeyId": "synthetic-access", "SecretAccessKey": "synthetic-secret",
                                "SessionToken": "synthetic." + payload + ".signature",
                                "Expiration": SimpleNamespace(isoformat=lambda: "2030-01-01T00:00:00Z")}}

    def put_object(self, **request):
        raise ClientError({"Error": {"Code": "AccessDenied"},
                           "ResponseMetadata": {"HTTPStatusCode": 403}}, "PutObject")

    def head_object(self, **request):
        raise ClientError({"Error": {"Code": "AccessDenied"},
                           "ResponseMetadata": {"HTTPStatusCode": 403}}, "HeadObject")


@pytest.mark.parametrize("mode", ["cpu_before", "cpu_after", "storage_before"])
def test_failed_verifier_does_not_claim_cpu_was_storage_only(tmp_path, monkeypatch, mode):
    if mode == "cpu_after" and sys.platform != "linux":
        pytest.skip("actual minimal CPU/HTTP runs on Linux; WIN01 remains pending")
    from scripts import verify_minio_publication as command
    from scripts.verify_minio_restart import CONTAINER, VOLUME

    config = tmp_path / "config"
    (config / "secrets").mkdir(parents=True)
    (config / "profile.json").write_text(json.dumps({"endpoint_url": command.ENDPOINT}), encoding="utf-8")
    (config / "certs").mkdir()
    (config / "certs/public.crt").write_bytes(b"synthetic; SDK does not open TLS")
    for name in ("root-user", "root-password"):
        (config / "secrets" / name).write_text("synthetic-root", encoding="ascii")

    def docker_inspect(argv, **kwargs):
        assert argv == ["docker", "inspect", CONTAINER]
        value = dict(Image="synthetic-image", Id="synthetic-container",
                     Config={"Labels": {"dsnnml.purpose": "isolated-synthetic-minio-acceptance-not-production"}},
                     Mounts=[{"Name": VOLUME, "Destination": "/data"}],
                     State={"StartedAt": "synthetic", "Status": "running"},
                     NetworkSettings={"Ports": {"9000/tcp": [{"HostIp": "127.0.0.1", "HostPort": "19443"}]}})
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps([value]))

    monkeypatch.setattr(subprocess, "run", docker_inspect)
    monkeypatch.setattr(command.boto3, "client", lambda *args, **kwargs: ExternalSDK(mode != "cpu_after"))
    output = tmp_path / "evidence"
    error = AssertionError if mode == "cpu_after" else ConnectionError
    with pytest.raises(error):
        command.verify(config_root=config, output=output, prefix="acceptance/output-report-failure/",
                       expected_image="synthetic-image", run_minimal_cpu=mode != "storage_before")
    report = json.loads((output / "acceptance.json").read_text("utf-8"))
    if mode == "cpu_after":
        # Public output artifacts prove this is after real training, not a mocked trainer.
        assert list((output / "jobs").glob("*/card.json"))
        assert list((output / "jobs").glob("*/onnx/*.onnx"))
    assert report["status"] == "failed" and report["production_approved"] is False
    assert report["algorithm_http_verified"] is False
    assert report["training_requested"] is (mode != "storage_before")
    assert report["http_acceptance_phase"] == ("entered" if mode == "cpu_after" else "not_started")
    if mode == "storage_before":
        assert report["training_executed"] is False
        assert report["scope"] == "real_minio_output_storage_only"
    else:
        assert report["training_executed"] is None
        assert report["scope"] == "real_minio_output_lstm_cpu_http"
    text = (output / "acceptance.json").read_text("utf-8")
    assert "synthetic-secret" not in text and "synthetic-root" not in text


def test_final_inventory_acceptance_requires_explicit_cpu_before_side_effects(tmp_path):
    from tests.service.minio_final_inventory_failure_acceptance import verify

    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError, match="explicit --run-minimal-cpu"):
        verify(config_root=tmp_path / "missing", output=output,
               prefix="acceptance/output-never-used/", expected_image="not-an-image")
    assert not output.exists()


def test_final_inventory_acceptance_keeps_platform_and_prefix_guards(tmp_path):
    from tests.service.minio_final_inventory_failure_acceptance import verify

    output = tmp_path / "must-not-exist"
    message = "new bounded synthetic output prefix required" if sys.platform == "linux" else "Linux Python 3.8.20"
    with pytest.raises(ValueError, match=message):
        verify(config_root=tmp_path / "missing", output=output, prefix="invalid-prefix",
               expected_image="not-an-image", run_minimal_cpu=True)
    assert not output.exists()
