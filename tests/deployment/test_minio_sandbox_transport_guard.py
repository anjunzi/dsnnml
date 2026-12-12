"""Reject unsafe sandbox transport before credentials or SDK construction."""

import json
from pathlib import Path

import pytest

from scripts import verify_minio_sandbox as sandbox


def profile(tmp_path):
    ca = tmp_path / "synthetic-ca.pem"
    ca.write_text("synthetic fixture; never used for a real connection", encoding="ascii")
    return dict(name="minio-test", endpoint_url="https://127.0.0.1:19443",
                bucket="dsnnml-acceptance-20261123-d38", read_prefixes=["acceptance/"],
                write_prefixes=["acceptance/"], ca_bundle=str(ca))


@pytest.mark.parametrize("changes", [
    {"endpoint_url": "http://127.0.0.1:19443"},
    {"endpoint_url": "https://user:password@127.0.0.1:19443"},
    {"endpoint_url": "https://127.0.0.1:19443/?query=1"},
    {"endpoint_url": "https://127.0.0.1:19443/path"},
    {"endpoint_url": "https://example.invalid:19443"},
    {"ca_bundle": False}, {"ca_bundle": True}, {"ca_bundle": "missing-ca.pem"},
    {"bucket": "real-task-data"},
])
def test_invalid_profile_rejected_before_secrets_or_client(tmp_path, monkeypatch, changes):
    raw = {**profile(tmp_path), **changes}
    (tmp_path / "profile.json").write_text(json.dumps(raw), encoding="utf-8")
    original = Path.read_text

    def read(path, *args, **kwargs):
        assert "secrets" not in path.parts, "credentials read before transport validation"
        return original(path, *args, **kwargs)

    def client(*args, **kwargs):
        pytest.fail("SDK constructed before transport validation")

    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(sandbox.boto3, "client", client)
    with pytest.raises(ValueError):
        sandbox.verify(tmp_path, tmp_path / "output")


@pytest.mark.parametrize("system_trust", [False, True])
def test_valid_profile_keeps_certificate_verification(tmp_path, monkeypatch, system_trust):
    raw = profile(tmp_path)
    if system_trust:
        raw["ca_bundle"] = None
    (tmp_path / "profile.json").write_text(json.dumps(raw), encoding="utf-8")
    secrets = tmp_path / "secrets"
    secrets.mkdir()
    (secrets / "root-user").write_text("synthetic-user", encoding="ascii")
    (secrets / "root-password").write_text("synthetic-password", encoding="ascii")
    calls = []

    class ClientBoundary(Exception):
        pass

    def client(service, **kwargs):
        calls.append((service, kwargs))
        raise ClientBoundary()

    monkeypatch.setattr(sandbox.boto3, "client", client)
    with pytest.raises(ClientBoundary):
        sandbox.verify(tmp_path, tmp_path / "output")
    assert len(calls) == 1
    assert calls[0][0] == "s3"
    assert calls[0][1]["verify"] == (True if system_trust else raw["ca_bundle"])
    assert calls[0][1]["endpoint_url"] == raw["endpoint_url"]
