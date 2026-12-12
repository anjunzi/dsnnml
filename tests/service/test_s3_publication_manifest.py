"""Fixed manifest from committed object versions; SDK stub, never real upload."""

import hashlib
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from urllib.parse import quote

import pytest
from botocore.response import StreamingBody
from botocore.stub import Stubber

from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from dsnnml.service.s3_publication_intent import S3PublicationIntent
from tests.service.test_s3_publication_receipts import DuringRead, add_read, receipt_case


@pytest.fixture
def published(tmp_path):
    repository, expected, config, source, sdk, key, uri = receipt_case(tmp_path)
    store = S3RemoteArtifactStore(config.profile, client=sdk)
    try:
        with Stubber(sdk) as stub:
            add_read(stub, key)
            repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
            add_read(stub, key.replace("model.onnx", "model_card.json"), b"{}")
            repository.record_publication_object(expected=expected, config=config, store=store, role="model_card",
                                                  uri=uri.replace("model.onnx", "model_card.json"))
            stub.assert_no_pending_responses()
        yield repository, repository.get_run_with_order("source-run"), config, source, store, sdk, key, uri
    finally:
        sdk.close()


def test_manifest_is_deterministic_redacted_and_does_not_change_the_run(published):
    repository, expected, config, source, _, _, _, _ = published
    payload = repository.publication_manifest(expected=expected, config=config)
    assert type(payload) is bytes and len(payload) <= 32768
    assert repository.publication_manifest(expected=expected, config=config) == payload
    assert json.loads(payload) == {
        "schema_version": "s3-run-manifest-v1", "qualification": "storage_receipt_only",
        "storage_profile": "model-output", "source_run_id": "source-run", "order_id": "order-1",
        "order_checksum": "sha256:4e08302d9f0c3cc716f9bb1c8e4013a4dec28434aa701bf01b317831f70b19fd",
        "intent_checksum": expected["run"]["s3_publication"]["intent_checksum"],
        "objects": expected["run"]["s3_publication"]["receipts"],
    }
    assert b"source_root" not in payload and b"endpoint_url" not in payload
    assert b"checkpoint" not in payload and str(source).encode() not in payload
    assert repository.get_run_with_order("source-run") == expected


def test_manifest_receipt_verifies_all_fixed_versions_and_replays_without_success(published):
    repository, expected, config, _, store, sdk, key, uri = published
    payload = repository.publication_manifest(expected=expected, config=config)
    manifest_key = key.replace("objects/model.onnx", "manifest.json")
    manifest_uri = uri.replace("objects/model.onnx", "manifest.json").replace("fixed-v1", "manifest-v1")
    with Stubber(sdk) as stub:
        for _ in range(2):
            add_read(stub, key)
            add_read(stub, key.replace("model.onnx", "model_card.json"), b"{}")
            add_read(stub, manifest_key, payload, "manifest-v1")
        recorded, replayed = repository.record_publication_object(
            expected=expected, config=config, store=store, role="manifest", uri=manifest_uri,
        )
        assert not replayed and recorded["status"] == "running"
        assert recorded["s3_publication"]["phase"] == "prepared"
        receipt = recorded["s3_publication"]["receipts"]["manifest"]
        assert receipt == dict(uri=manifest_uri, size_bytes=len(payload), checksum="sha256:" + hashlib.sha256(payload).hexdigest())
        again, replayed = repository.record_publication_object(
            expected=expected, config=config, store=store, role="manifest", uri=manifest_uri,
        )
        assert replayed and again == recorded
        stub.assert_no_pending_responses()
    observed = repository.get_run_with_order("source-run")
    assert repository.publication_manifest(expected=observed, config=config) == payload
    assert repository.get_run("source-run") == recorded


@pytest.mark.parametrize("partial", [False, True])
def test_missing_object_receipt_never_produces_or_registers_manifest(tmp_path, partial):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        if partial:
            add_read(stub, key)
            repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        observed = repository.get_run_with_order("source-run")
        with pytest.raises(ValueError, match="both fixed"):
            repository.publication_manifest(expected=observed, config=config)
        with pytest.raises(ValueError, match="both fixed"):
            repository.record_publication_object(expected=observed, config=config, store=store,
                                                  role="manifest", uri=uri.replace("objects/model.onnx", "manifest.json"))
        stub.assert_no_pending_responses()
    assert repository.get_run_with_order("source-run") == observed


@pytest.mark.parametrize("fault", ["model_changed", "card_changed", "manifest_whitespace", "manifest_denied"])
def test_manifest_failure_preserves_existing_object_receipts(published, fault):
    repository, expected, config, source, store, sdk, key, uri = published
    payload = repository.publication_manifest(expected=expected, config=config)
    manifest_key = key.replace("objects/model.onnx", "manifest.json")
    manifest_uri = uri.replace("objects/model.onnx", "manifest.json")
    with Stubber(sdk) as stub:
        add_read(stub, key, b"bad" if fault == "model_changed" else b"abc")
        if fault != "model_changed":
            add_read(stub, key.replace("model.onnx", "model_card.json"), b"[]" if fault == "card_changed" else b"{}")
        if fault == "manifest_whitespace":
            add_read(stub, manifest_key, payload + b" ")
        elif fault == "manifest_denied":
            stub.add_client_error("get_object", "AccessDenied", "synthetic-private-detail", http_status_code=403,
                                  expected_params={"Bucket": "algorithm-test", "Key": manifest_key, "VersionId": "fixed-v1"})
        with pytest.raises(S3ArtifactStoreError) as caught:
            repository.record_publication_object(expected=expected, config=config, store=store, role="manifest", uri=manifest_uri)
        assert "private-detail" not in str(caught.value)
        stub.assert_no_pending_responses()
    assert repository.get_run_with_order("source-run") == expected
    assert (source / "step.onnx").read_bytes() == b"abc" and (source / "card.json").read_bytes() == b"{}"


@pytest.mark.parametrize("fault", ["canceling", "source_changed", "commit_failure", "cancel_callback"])
def test_manifest_commit_rechecks_after_all_network_reads(published, fault):
    repository, expected, config, source, store, sdk, key, uri = published
    payload = repository.publication_manifest(expected=expected, config=config)
    canceled, unlocked = [], []

    def during_read():
        with closing(sqlite3.connect(repository.db_path, timeout=0)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            unlocked.append(True)
            if fault == "commit_failure":
                connection.execute("CREATE TRIGGER refuse_manifest BEFORE UPDATE ON training_runs "
                                   "BEGIN SELECT RAISE(ABORT, 'synthetic manifest commit failure'); END")
        if fault == "canceling":
            repository.upsert_run(dict(expected["run"], status="canceling"))
        elif fault == "source_changed":
            (source / "card.json").write_bytes(b"[]")
        elif fault == "cancel_callback":
            canceled.append(True)

    def check():
        if canceled:
            raise RuntimeError("synthetic canceled")

    body = DuringRead(payload, during_read)
    with Stubber(sdk) as stub:
        add_read(stub, key)
        add_read(stub, key.replace("model.onnx", "model_card.json"), b"{}")
        stub.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": len(payload),
                          "Body": StreamingBody(body, len(payload))},
                          {"Bucket": "algorithm-test", "Key": key.replace("objects/model.onnx", "manifest.json"), "VersionId": "fixed-v1"})
        error_type = sqlite3.IntegrityError if fault == "commit_failure" else RuntimeError if fault == "cancel_callback" else ValueError
        with pytest.raises(error_type):
            repository.record_publication_object(expected=expected, config=config, store=store, role="manifest",
                                                  uri=uri.replace("objects/model.onnx", "manifest.json"), cancel_check=check)
        stub.assert_no_pending_responses()
    assert unlocked == [True] and body.closed
    assert repository.get_run("source-run")["s3_publication"] == expected["run"]["s3_publication"]


def test_saved_manifest_is_immutable_and_old_writers_preserve_all_receipts(published):
    repository, expected, config, _, store, sdk, key, uri = published
    payload = repository.publication_manifest(expected=expected, config=config)
    manifest_uri = uri.replace("objects/model.onnx", "manifest.json")
    with Stubber(sdk) as stub:
        add_read(stub, key)
        add_read(stub, key.replace("model.onnx", "model_card.json"), b"{}")
        add_read(stub, key.replace("objects/model.onnx", "manifest.json"), payload)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="manifest", uri=manifest_uri)
        with pytest.raises(ValueError, match="version is immutable"):
            repository.record_publication_object(expected=expected, config=config, store=store, role="manifest", uri=manifest_uri.replace("fixed-v1", "fixed-v2"))
        stub.assert_no_pending_responses()
    intent = S3PublicationIntent(expected["run"]["s3_publication"]["intent_json"].encode("utf-8"))
    replay, repeated = repository.register_publication_intent(expected=expected, intent=intent, config=config)
    assert repeated and replay == recorded
    repository.upsert_run(dict(expected["run"], status="failed"))
    assert repository.get_run("source-run")["s3_publication"] == recorded["s3_publication"]


def test_internal_and_remote_manifest_schemas_match_actual_records(published):
    import jsonschema

    repository, expected, config, _, store, sdk, key, uri = published
    payload = repository.publication_manifest(expected=expected, config=config)
    with Stubber(sdk) as stub:
        add_read(stub, key)
        add_read(stub, key.replace("model.onnx", "model_card.json"), b"{}")
        add_read(stub, key.replace("objects/model.onnx", "manifest.json"), payload)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="manifest",
                                                            uri=uri.replace("objects/model.onnx", "manifest.json"))
        stub.assert_no_pending_responses()
    root = Path(__file__).resolve().parents[2]
    for filename, value in (("s3-run-publication.schema.json", recorded["s3_publication"]),
                            ("s3-run-manifest.schema.json", json.loads(payload))):
        schema = json.loads((root / "contracts" / filename).read_text("utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)
        validator = jsonschema.Draft202012Validator(schema)
        validator.validate(value)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(dict(value, source_root="private"))
        bad = deepcopy(value)
        bad["receipts" if "receipts" in bad else "objects"].pop("model_card")
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(bad)


@pytest.mark.parametrize("length", [1024, 1025])
def test_version_encoding_is_bounded_and_manifest_fits_reserved_bytes(tmp_path, length):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    version = "\U0001f600" * length
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        for role, object_key, data in (("model", key, b"abc"),
                                      ("model_card", key.replace("model.onnx", "model_card.json"), b"{}")):
            target = uri.replace(key, object_key).replace("fixed-v1", quote(version, safe=""))
            if length == 1025:
                with pytest.raises(ValueError, match="canonical object version"):
                    repository.record_publication_object(expected=expected, config=config, store=store, role=role, uri=target)
                continue
            add_read(stub, object_key, data, version)
            repository.record_publication_object(expected=expected, config=config, store=store, role=role, uri=target)
        stub.assert_no_pending_responses()
    current = repository.get_run_with_order("source-run")
    if length == 1024:
        payload = repository.publication_manifest(expected=current, config=config)
        assert 24000 < len(payload) <= 32768
    else:
        assert current == expected


@pytest.mark.parametrize("fault", ["forged_version", "changed_source", "failed"])
def test_manifest_build_rejects_changed_authority_without_rewriting_any_state(published, fault):
    repository, expected, config, source, _, _, _, uri = published
    observed = deepcopy(expected)
    if fault == "forged_version":
        observed["run"]["s3_publication"]["receipts"]["model"]["uri"] = uri.replace("fixed-v1", "fixed-v2")
    elif fault == "changed_source":
        (source / "step.onnx").write_bytes(b"bad")
    else:
        repository.upsert_run(dict(expected["run"], status="failed"))
    before = repository.get_run_with_order("source-run")
    with pytest.raises(ValueError):
        repository.publication_manifest(expected=observed, config=config)
    assert repository.get_run_with_order("source-run") == before
