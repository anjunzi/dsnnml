"""Immutable publication contract; synthetic bytes only, no model qualification."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest


def prepared(tmp_path):
    from dsnnml.service.s3_publication_config import load_publication_config

    root = Path(__file__).resolve().parents[2]
    path = root / "contracts/examples/s3-publication-service.json"
    config = load_publication_config(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    source = tmp_path / "source-run"
    source.mkdir()
    (source / "step.onnx").write_bytes(b"abc")
    (source / "card.json").write_bytes(b"{}")
    arguments = dict(config=config, source_root=source, source_run_id="source-run",
                     order_id="order-1", order_checksum="sha256:" + "a" * 64,
                     files={"model": "step.onnx", "model_card": "card.json"})
    return source, arguments


def test_freeze_pins_exact_roles_bytes_and_source_identity_without_writes(tmp_path):
    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    source, arguments = prepared(tmp_path)
    intent = freeze_publication_intent(**arguments)
    value = json.loads(intent.payload)
    assert value["schema_version"] == "s3-publication-intent-v1"
    assert value["source_run_id"] == "source-run"
    assert value["order_id"] == "order-1"
    assert value["order_checksum"] == "sha256:" + "a" * 64
    assert value["objects"]["model"] == {
        "path": "step.onnx", "size_bytes": 3,
        "checksum": "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }
    assert set(value["objects"]) == {"model", "model_card"}
    assert value["manifest_budget_bytes"] == 32768
    assert value["total_source_bytes"] == 5
    assert value["config_sha256"] == arguments["config"].sha256
    assert freeze_publication_intent(**arguments).payload == intent.payload
    assert sorted(p.name for p in source.iterdir()) == ["card.json", "step.onnx"]


@pytest.mark.parametrize("fault", [
    "extra_role", "missing_role", "absolute_path", "parent_path", "windows_path",
    "empty_segment", "empty_file", "wrong_extension", "missing_file", "directory",
    "relative_root", "wrong_run", "wrong_order_checksum", "object_budget", "total_budget",
])
def test_freeze_refuses_unsafe_or_unbounded_source_without_modification(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
    )

    source, args = prepared(tmp_path)
    if fault == "extra_role":
        args["files"]["checkpoint"] = "step.onnx"
    elif fault == "missing_role":
        args["files"].pop("model_card")
    elif fault == "absolute_path":
        args["files"]["model"] = (source / "step.onnx").as_posix()
    elif fault == "parent_path":
        args["files"]["model"] = "../step.onnx"
    elif fault == "windows_path":
        args["files"]["model"] = "C:\\private\\step.onnx"
    elif fault == "empty_segment":
        args["files"]["model"] = "nested//step.onnx"
    elif fault == "empty_file":
        (source / "step.onnx").write_bytes(b"")
    elif fault == "wrong_extension":
        (source / "checkpoint.pt").write_bytes(b"abc")
        args["files"]["model"] = "checkpoint.pt"
    elif fault == "missing_file":
        args["files"]["model"] = "absent.onnx"
    elif fault == "directory":
        (source / "nested.onnx").mkdir()
        args["files"]["model"] = "nested.onnx"
    elif fault == "relative_root":
        args["source_root"] = Path("source-run")
    elif fault == "wrong_run":
        args["source_run_id"] = "../another-run"
    elif fault == "wrong_order_checksum":
        args["order_checksum"] = "etag:unknown"
    elif fault in {"object_budget", "total_budget"}:
        budgets = dict(max_object_bytes=2) if fault == "object_budget" else dict(
            max_object_bytes=32768, max_publication_bytes=32772)
        args["config"] = replace(args["config"], profile=replace(args["config"].profile, **budgets))
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    with pytest.raises(S3PublicationIntentError) as error:
        freeze_publication_intent(**args)
    assert str(source) not in str(error.value)
    assert before == {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}


@pytest.mark.parametrize("fault", ["run", "order", "order_checksum", "root", "config_digest", "profile"])
def test_loaded_intent_cannot_be_rebound_to_different_owner_or_config(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
        load_publication_intent,
    )

    source, args = prepared(tmp_path)
    intent = freeze_publication_intent(**args)
    args.pop("files")
    if fault == "run":
        args["source_run_id"] = "another-run"
    elif fault == "order":
        args["order_id"] = "another-order"
    elif fault == "order_checksum":
        args["order_checksum"] = "sha256:" + "b" * 64
    elif fault == "root":
        other = tmp_path / "another-root"
        other.mkdir()
        for p in source.iterdir():
            (other / p.name).write_bytes(p.read_bytes())
        args["source_root"] = other
    elif fault == "config_digest":
        args["config"] = replace(args["config"], sha256="b" * 64)
    else:
        args["config"] = replace(args["config"], profile=replace(args["config"].profile, bucket="another-bucket"))
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(intent.payload, checksum=intent.checksum, **args)
    assert (source / "step.onnx").read_bytes() == b"abc"


@pytest.mark.parametrize("fault", ["wrong_digest", "unknown_field", "size", "checksum", "extra_role",
                                   "noncanonical", "duplicate", "invalid_utf8", "oversized", "nonfinite"])
def test_candidate_rehash_cannot_repair_a_corrupt_or_noncanonical_intent(tmp_path, fault):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
        load_publication_intent,
    )

    source, args = prepared(tmp_path)
    intent = freeze_publication_intent(**args)
    args.pop("files")
    value = json.loads(intent.payload)
    if fault == "unknown_field":
        value["secret_key"] = "synthetic-do-not-expose"
    elif fault == "size":
        value["objects"]["model"]["size_bytes"] = True
    elif fault == "checksum":
        value["objects"]["model"]["checksum"] = "sha256:" + "b" * 64
    elif fault == "extra_role":
        value["objects"]["checkpoint"] = value["objects"]["model"]
    elif fault == "nonfinite":
        value["total_source_bytes"] = float("nan")
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if fault == "noncanonical":
        payload += b" "
    elif fault == "duplicate":
        payload = payload[:-1] + b',"schema_version":"s3-publication-intent-v1"}'
    elif fault == "invalid_utf8":
        payload = b"\xff"
    elif fault == "oversized":
        payload = b" " * 65537
    checksum = "sha256:" + ("b" * 64 if fault == "wrong_digest" else hashlib.sha256(payload).hexdigest())
    with pytest.raises(S3PublicationIntentError) as error:
        load_publication_intent(payload, checksum=checksum, **args)
    assert "synthetic-do-not-expose" not in str(error.value)
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_restore_rechecks_pinned_sources_and_rejects_same_size_changed_model(tmp_path):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
        load_publication_intent,
    )

    source, arguments = prepared(tmp_path)
    intent = freeze_publication_intent(**arguments)
    expected = {key: value for key, value in arguments.items() if key != "files"}
    loaded = load_publication_intent(intent.payload, checksum=intent.checksum, **expected)
    assert loaded == intent
    (source / "step.onnx").write_bytes(b"abd")
    with pytest.raises(S3PublicationIntentError):
        load_publication_intent(intent.payload, checksum=intent.checksum, **expected)
    assert (source / "step.onnx").read_bytes() == b"abd"
    assert (source / "card.json").read_bytes() == b"{}"
    assert sorted(p.name for p in source.iterdir()) == ["card.json", "step.onnx"]


def test_network_source_root_is_rejected_before_any_filesystem_probe(tmp_path, monkeypatch):
    from dsnnml.service.s3_publication_intent import (
        S3PublicationIntentError,
        freeze_publication_intent,
    )

    _, args = prepared(tmp_path)
    args["source_root"] = "//untrusted.invalid/share/run"

    def no_probe(*unused, **kwargs):
        raise AssertionError("network source must be rejected lexically before filesystem access")

    with pytest.raises(S3PublicationIntentError):
        with monkeypatch.context() as patch:
            patch.setattr(Path, "stat", no_probe)
            patch.setattr(Path, "lstat", no_probe)
            freeze_publication_intent(**args)


def test_internal_intent_schema_describes_frozen_record_not_http_authority(tmp_path):
    import jsonschema

    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    _, args = prepared(tmp_path)
    intent = freeze_publication_intent(**args)
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "contracts/s3-publication-intent.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    record = json.loads(intent.payload)
    validator.validate(record)
    for key, value in (("checkpoint", {}), ("authorized", True), ("schema_version", "unknown"),
                       ("total_source_bytes", True), ("source_run_id", "../elsewhere")):
        assert not validator.is_valid(dict(record, **{key: value}))
    invalid = json.loads(intent.payload)
    invalid["objects"]["model"]["size_bytes"] = True
    assert not validator.is_valid(invalid)
