"""Maintainer output configuration only; no network, jobs or model loading."""

import hashlib
import json
import socket
from dataclasses import replace
from pathlib import Path

import pytest


def configuration():
    return {
        "schema_version": "s3-publication-service-v1",
        "profile": {
            "name": "model-output",
            "endpoint_url": "https://storage.example.invalid",
            "bucket": "algorithm-test",
            "read_prefixes": ["models/approved/"],
            "write_prefixes": ["models/approved/"],
        },
    }


def write_configuration(tmp_path, value):
    path = tmp_path / "output.json"
    payload = json.dumps(value).encode("utf-8")
    path.write_bytes(payload)
    return path, hashlib.sha256(payload).hexdigest()


# All required fields remain valid; only the repeated key must cause rejection.
DUPLICATE_CONFIGURATION_BYTES = (json.dumps(configuration())[:-1]
    + ', "schema_version":"s3-publication-service-v1"}').encode("utf-8")


def test_output_configuration_is_pinned_readonly_and_does_not_open_a_client(tmp_path, monkeypatch):
    from dsnnml.service.s3_publication_config import load_publication_config

    def forbidden(*args, **kwargs):
        raise AssertionError("configuration loading must not open network connections")

    path, digest = write_configuration(tmp_path, configuration())
    before = path.read_bytes()
    monkeypatch.setattr(socket, "socket", forbidden)
    config = load_publication_config(path, sha256=digest)
    assert config.sha256 == digest
    assert config.profile.name == "model-output"
    assert config.profile.read_prefixes == config.profile.write_prefixes == ("models/approved/",)
    assert config.component == "LSTMBlackbox"
    assert config.delivery_format == "onnx"
    assert config.roles == ("model", "model_card", "manifest")
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


def test_output_scope_must_not_overlap_the_service_input_scope(tmp_path):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    path, digest = write_configuration(tmp_path, configuration())
    config = load_publication_config(path, sha256=digest)
    input_profile = replace(config.profile, name="dataset-input", write_prefixes=(),
                            read_prefixes=("datasets/approved/",))
    config.require_separate_input(input_profile)
    for prefix in ("models/", "models/approved/", "models/approved/child/"):
        with pytest.raises(S3PublicationConfigurationError):
            config.require_separate_input(replace(input_profile, read_prefixes=(prefix,)))
    with pytest.raises(S3PublicationConfigurationError):
        config.require_separate_input(replace(input_profile, name=config.profile.name))


@pytest.mark.parametrize("fault", [
    "wrong_digest", "old_input_schema", "credentials", "checkpoints", "unknown_profile",
    "http", "endpoint_secret", "zero_port", "invalid_port", "missing_read", "no_write", "different_readback",
    "two_prefixes", "root_prefix", "parent_prefix", "empty_segment", "encoded_prefix",
    "over_budget", "object_over_total", "boolean_budget", "relative_ca",
])
def test_unapproved_or_unsafe_output_configuration_is_rejected_without_side_effects(tmp_path, fault):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    raw = configuration()
    profile = raw["profile"]
    if fault == "old_input_schema":
        raw["schema_version"] = "s3-production-service-v1"
    elif fault == "credentials":
        raw["secret_key"] = "synthetic-must-not-appear"
    elif fault == "checkpoints":
        raw["roles"] = ["checkpoint"]
    elif fault == "unknown_profile":
        profile["secret_key"] = "synthetic-must-not-appear"
    elif fault == "http":
        profile["endpoint_url"] = "http://storage.example.invalid"
    elif fault == "endpoint_secret":
        profile["endpoint_url"] = "https://user:synthetic-must-not-appear@storage.example.invalid"
    elif fault in {"zero_port", "invalid_port"}:
        profile["endpoint_url"] = "https://storage.example.invalid:" + ("0" if fault == "zero_port" else "65536")
    elif fault == "missing_read":
        profile.pop("read_prefixes")
    elif fault == "no_write":
        profile["write_prefixes"] = []
    elif fault == "different_readback":
        profile["read_prefixes"] = ["datasets/"]
    elif fault == "two_prefixes":
        profile["read_prefixes"] = profile["write_prefixes"] = ["models/a/", "models/b/"]
    elif fault in {"root_prefix", "parent_prefix", "empty_segment", "encoded_prefix"}:
        prefix = {"root_prefix": "/", "parent_prefix": "models/../",
                  "empty_segment": "models//", "encoded_prefix": "models/%2e%2e/"}[fault]
        profile["read_prefixes"] = profile["write_prefixes"] = [prefix]
    elif fault == "over_budget":
        profile["max_publication_bytes"] = 268435457
    elif fault == "object_over_total":
        profile.update(max_object_bytes=10, max_publication_bytes=9)
    elif fault == "boolean_budget":
        profile["max_object_bytes"] = True
    elif fault == "relative_ca":
        profile["ca_bundle"] = "not-an-approved-absolute-ca.pem"
    path, digest = write_configuration(tmp_path, raw)
    before = path.read_bytes()
    with pytest.raises(S3PublicationConfigurationError) as error:
        load_publication_config(path, sha256="0" * 64 if fault == "wrong_digest" else digest)
    assert "synthetic-must-not-appear" not in str(error.value)
    assert "storage.example.invalid" not in str(error.value)
    assert path.read_bytes() == before and list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("payload", [
    DUPLICATE_CONFIGURATION_BYTES,
    b'{"profile":NaN}', b'\xff', b'[]', b' ' * (256 * 1024 + 1),
], ids=["duplicate-key", "nonfinite", "invalid-encoding", "not-object", "oversized"])
def test_reviewed_digest_does_not_make_invalid_or_oversized_json_valid(tmp_path, payload):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    path = tmp_path / "invalid.json"
    path.write_bytes(payload)
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path, sha256=hashlib.sha256(payload).hexdigest())
    assert path.read_bytes() == payload


def test_existing_input_loader_still_refuses_the_new_write_configuration(tmp_path):
    from dsnnml.service.s3_service_config import S3ConfigurationError, load_s3_config

    path, digest = write_configuration(tmp_path, configuration())
    with pytest.raises(S3ConfigurationError):
        load_s3_config(path, sha256=digest)


def test_overlap_check_normalizes_https_default_port_and_requires_readonly_input(tmp_path):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    path, digest = write_configuration(tmp_path, configuration())
    config = load_publication_config(path, sha256=digest)
    for endpoint in ("https://STORAGE.example.invalid:443/", "https://storage.example.invalid/"):
        with pytest.raises(S3PublicationConfigurationError):
            config.require_separate_input(replace(config.profile, name="input", write_prefixes=(),
                                                   endpoint_url=endpoint))
    with pytest.raises(S3PublicationConfigurationError):
        config.require_separate_input(replace(config.profile, name="input"))


def test_loader_refuses_directory_and_relative_paths(tmp_path, monkeypatch):
    from dsnnml.service.s3_publication_config import (
        S3PublicationConfigurationError,
        load_publication_config,
    )

    path, digest = write_configuration(tmp_path, configuration())
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(tmp_path, sha256=digest)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(S3PublicationConfigurationError):
        load_publication_config(path.name, sha256=digest)


def test_documented_schema_and_example_match_the_bounded_output_contract(tmp_path):
    import jsonschema

    from dsnnml.service.s3_publication_config import load_publication_config

    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "contracts/s3-publication-service.schema.json").read_text(encoding="utf-8"))
    example = json.loads((root / "contracts/examples/s3-publication-service.json").read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(example)
    path, digest = write_configuration(tmp_path, example)
    config = load_publication_config(path, sha256=digest)
    assert config.roles == ("model", "model_card", "manifest")
    for key, value in (("secret_key", "not-a-secret"), ("roles", ["checkpoint"]),
                       ("enabled", True)):
        assert not validator.is_valid(dict(example, **{key: value}))
    for key, value in (("secret_key", "not-a-secret"), ("read_prefixes", []),
                       ("write_prefixes", ["a/", "b/"]), ("write_prefixes", ["a/../"]),
                       ("write_prefixes", ["a//"]), ("write_prefixes", ["a/%2f/"]),
                       ("max_publication_bytes", 268435457), ("max_object_bytes", True)):
        assert not validator.is_valid(dict(example, profile=dict(example["profile"], **{key: value})))
