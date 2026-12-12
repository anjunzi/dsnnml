"""Synchronous original-Run upload through a stubbed SDK, never real S3."""

import base64
import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from botocore.stub import ANY, Stubber

from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from tests.service.test_s3_publication_receipts import DuringRead, add_read, receipt_case


def add_put(stub, key, data, *, conflict=False):
    params = dict(Bucket="algorithm-test", Key=key, Body=ANY, ContentLength=len(data),
                  IfNoneMatch="*", ChecksumSHA256=base64.b64encode(hashlib.sha256(data).digest()).decode("ascii"),
                  ContentType="application/octet-stream")
    if conflict:
        stub.add_client_error("put_object", service_error_code="PreconditionFailed", http_status_code=412,
                              expected_params=params)
        stub.add_response("head_object", {"VersionId": "fixed-v1", "ContentLength": len(data)},
                          {"Bucket": "algorithm-test", "Key": key})
    else:
        stub.add_response("put_object", {"VersionId": "fixed-v1"}, params)
    add_read(stub, key, data)


def manifest_bytes(expected, key):
    objects = {}
    for role, suffix, data in (("model", "model.onnx", b"abc"), ("model_card", "model_card.json", b"{}")):
        objects[role] = dict(uri="s3://algorithm-test/" + key.rsplit("/", 1)[0] + "/" + suffix + "?versionId=fixed-v1",
                             size_bytes=len(data), checksum="sha256:" + hashlib.sha256(data).hexdigest())
    intent = json.loads(expected["run"]["s3_publication"]["intent_json"])
    value = dict(schema_version="s3-run-manifest-v1", qualification="storage_receipt_only",
                 storage_profile="model-output", source_run_id="source-run", order_id="order-1",
                 order_checksum=intent["order_checksum"], intent_checksum=expected["run"]["s3_publication"]["intent_checksum"],
                 objects=objects)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def successful_upload(stub, expected, key, *, conflict=False):
    card = key.rsplit("/", 1)[0] + "/model_card.json"
    manifest = key.rsplit("/objects/", 1)[0] + "/manifest.json"
    for target, data in ((key, b"abc"), (card, b"{}")):
        add_put(stub, target, data, conflict=conflict)
        add_read(stub, target, data)
    payload = manifest_bytes(expected, key)
    add_put(stub, manifest, payload, conflict=conflict)
    add_read(stub, key)
    add_read(stub, card, b"{}")
    add_read(stub, manifest, payload)
    return {key: b"abc", card: b"{}", manifest: payload}


@pytest.mark.parametrize("conflict", [False, True])
def test_synchronous_upload_registers_before_put_and_never_marks_run_success(tmp_path, conflict):
    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, source, sdk, key, _ = receipt_case(tmp_path)
    observed = []
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        payloads = successful_upload(stub, expected, key, conflict=conflict)

        def before_put(params, **kwargs):
            current = repository.get_run("source-run")
            assert current["s3_publication_execution"]["state"] == "active"
            assert current["status"] == "running"
            # A second real writer can acquire SQLite while remote I/O occurs.
            with closing(repository._connect()) as connection:
                connection.execute("PRAGMA busy_timeout=0")
                connection.execute("BEGIN IMMEDIATE")
                connection.rollback()
            assert params["Body"].read() == payloads[params["Key"]]
            observed.append(params["Key"])

        sdk.meta.events.register("before-parameter-build.s3.PutObject", before_put)
        result = publish(repository, expected=expected, config=config, store=store)
        stub.assert_no_pending_responses()
    assert len(observed) == 3
    assert result == repository.get_run("source-run")
    assert result["status"] == "running"
    assert result["s3_publication_execution"]["outcome"] == "normal"
    assert set(result["s3_publication"]["receipts"]) == {"model", "model_card", "manifest"}
    assert result["s3_publication"]["phase"] == "prepared"
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert (source / "card.json").read_bytes() == b"{}"


@pytest.mark.parametrize("stage", ["model", "model_card", "manifest"])
def test_upload_failure_preserves_partial_receipts_and_originals(tmp_path, stage):
    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, source, sdk, key, _ = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        card = key.rsplit("/", 1)[0] + "/model_card.json"
        if stage != "model":
            add_put(stub, key, b"abc")
            add_read(stub, key)
        if stage == "manifest":
            add_put(stub, card, b"{}")
            add_read(stub, card, b"{}")
        stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises(S3ArtifactStoreError, match="publication failed"):
            publish(repository, expected=expected, config=config, store=store)
        stub.assert_no_pending_responses()
    current = repository.get_run("source-run")
    assert set(current["s3_publication"]["receipts"]) == {
        "model": set(), "model_card": {"model"}, "manifest": {"model", "model_card"},
    }[stage]
    assert current["status"] == "running"
    assert current["s3_publication_execution"]["outcome"] == "exception"
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert (source / "card.json").read_bytes() == b"{}"


def test_known_receipts_only_read_fixed_versions_within_active_invocation(tmp_path):
    from dsnnml.service.s3_publication_upload import _publish_pending

    repository, expected, config, _, sdk, key, _ = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        successful_upload(stub, expected, key)
        with repository.publication_execution(expected=expected, config=config) as execution:
            _publish_pending(repository, expected=repository.get_run_with_order("source-run"),
                             config=config, store=store, execution=execution)
            current = repository.get_run_with_order("source-run")
            card = key.rsplit("/", 1)[0] + "/model_card.json"
            manifest = key.rsplit("/objects/", 1)[0] + "/manifest.json"
            add_read(stub, key)
            add_read(stub, card, b"{}")
            add_read(stub, key)
            add_read(stub, card, b"{}")
            add_read(stub, manifest, manifest_bytes(expected, key))
            result = _publish_pending(repository, expected=current, config=config, store=store, execution=execution)
            assert result == current["run"]
        stub.assert_no_pending_responses()
        with pytest.raises(ValueError, match="closed"):
            _publish_pending(repository, expected=repository.get_run_with_order("source-run"),
                             config=config, store=store, execution=execution)


def test_failed_upload_cannot_reopen_or_silently_retrain_original_run(tmp_path):
    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, source, sdk, _, _ = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises(S3ArtifactStoreError):
            publish(repository, expected=expected, config=config, store=store)
        with pytest.raises(ValueError, match="fresh registered intent"):
            publish(repository, expected=repository.get_run_with_order("source-run"), config=config, store=store)
        stub.assert_no_pending_responses()
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert repository.confirm_publication_stopped("source-run")["recovery_authorized"] is False


@pytest.mark.parametrize("fault", ["source", "cancel", "order", "commit"])
def test_remote_success_followed_by_local_fault_never_records_unconfirmed_receipt(tmp_path, fault):
    from botocore.response import StreamingBody

    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, source, sdk, key, _ = receipt_case(tmp_path)

    def disturb():
        if fault == "source":
            (source / "card.json").write_bytes(b"changed")
        elif fault == "cancel":
            repository.upsert_run(dict(repository.get_run("source-run"), cancel_requested=True))
        else:
            with closing(repository._connect()) as connection, connection:
                if fault == "order":
                    connection.execute("UPDATE production_orders SET order_json = ? WHERE order_id = ?",
                                       ('{"order_id":"order-1","modified":true}', "order-1"))
                else:
                    connection.execute("""CREATE TRIGGER refuse_receipt BEFORE UPDATE ON training_runs
                        WHEN json_extract(NEW.status_json, '$.s3_publication.receipts.model') IS NOT NULL
                        BEGIN SELECT RAISE(ABORT, 'synthetic receipt commit failure'); END""")

    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_put(stub, key, b"abc")
        stub.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": 3,
                          "Body": StreamingBody(DuringRead(b"abc", disturb), 3)},
                          {"Bucket": "algorithm-test", "Key": key, "VersionId": "fixed-v1"})
        with pytest.raises((ValueError, sqlite3.IntegrityError), match="changed|recheck failed|receipt commit failure|execution record"):
            publish(repository, expected=expected, config=config, store=store)
        stub.assert_no_pending_responses()
    current = repository.get_run("source-run")
    assert current["s3_publication"]["receipts"] == {}
    assert current["status"] == "running"
    assert (source / "step.onnx").read_bytes() == b"abc"
    # Changed authoritative order invalidates the invocation binding: no forged return.
    assert current["s3_publication_execution"]["state"] == ("active" if fault == "order" else "returned")


def test_wrong_profile_does_not_register_or_upload(tmp_path):
    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, _, sdk, _, _ = receipt_case(tmp_path)
    with Stubber(sdk), S3RemoteArtifactStore(replace(config.profile, name="another"), client=sdk) as store:
        with pytest.raises(ValueError, match="approved output profile"):
            publish(repository, expected=expected, config=config, store=store)
    assert repository.get_run_with_order("source-run") == expected


@pytest.mark.parametrize("confirmed", [True, False])
def test_lost_put_response_only_discovers_and_reads_back_never_repeats_put(tmp_path, monkeypatch, confirmed):
    from botocore.exceptions import ReadTimeoutError

    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, source, sdk, key, _ = receipt_case(tmp_path)
    attempts = []

    def lost_response(**kwargs):
        assert kwargs["IfNoneMatch"] == "*"
        assert kwargs["Body"].read() == b"abc"
        attempts.append(kwargs["Key"])
        raise ReadTimeoutError(endpoint_url="https://storage.example.invalid")

    monkeypatch.setattr(sdk, "put_object", lost_response)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        if confirmed:
            stub.add_response("head_object", {"VersionId": "fixed-v1", "ContentLength": 3},
                              {"Bucket": "algorithm-test", "Key": key})
            add_read(stub, key)
            add_read(stub, key)

            def stop_after_model():
                if repository.get_run("source-run")["s3_publication"]["receipts"]:
                    raise RuntimeError("synthetic stop after confirmed model")

            with pytest.raises(RuntimeError, match="synthetic stop"):
                publish(repository, expected=expected, config=config, store=store, cancel_check=stop_after_model)
        else:
            stub.add_client_error("head_object", service_error_code="AccessDenied", http_status_code=403,
                                  expected_params={"Bucket": "algorithm-test", "Key": key})
            with pytest.raises(S3ArtifactStoreError, match="unconfirmed"):
                publish(repository, expected=expected, config=config, store=store)
        stub.assert_no_pending_responses()
    assert attempts == [key]
    current = repository.get_run("source-run")
    assert set(current["s3_publication"]["receipts"]) == ({"model"} if confirmed else set())
    assert current["status"] == "running"
    assert current["s3_publication_execution"]["outcome"] == "exception"
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_manifest_readback_failure_keeps_object_receipts_and_removes_only_owned_temp(tmp_path):
    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, source, sdk, key, _ = receipt_case(tmp_path)
    card = key.rsplit("/", 1)[0] + "/model_card.json"
    manifest = key.rsplit("/objects/", 1)[0] + "/manifest.json"
    temporary = []

    def inspect_temporary(params, **kwargs):
        if params["Key"] == manifest:
            temporary.append(Path(params["Body"].name))
            assert temporary[-1].is_file()

    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        for target, data in ((key, b"abc"), (card, b"{}")):
            add_put(stub, target, data)
            add_read(stub, target, data)
        payload = manifest_bytes(expected, key)
        add_put(stub, manifest, payload)
        add_read(stub, key)
        add_read(stub, card, b"{}")
        add_read(stub, manifest, b"x" * len(payload))
        sdk.meta.events.register("before-parameter-build.s3.PutObject", inspect_temporary)
        with pytest.raises(S3ArtifactStoreError, match="bytes differ"):
            publish(repository, expected=expected, config=config, store=store)
        stub.assert_no_pending_responses()
    assert len(temporary) == 1 and not temporary[0].parent.exists()
    current = repository.get_run("source-run")
    assert set(current["s3_publication"]["receipts"]) == {"model", "model_card"}
    assert current["s3_publication_execution"]["outcome"] == "exception"
    assert (source / "card.json").read_bytes() == b"{}"


def test_unowned_upload_refuses_before_sdk_call(tmp_path):
    from dsnnml.service.s3_publication_upload import _publish_pending

    repository, expected, config, _, sdk, _, _ = receipt_case(tmp_path)
    with Stubber(sdk), S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(ValueError, match="registered active owner"):
            _publish_pending(repository, expected=expected, config=config, store=store, execution=None)
    assert repository.get_run_with_order("source-run") == expected


def test_pre_start_cancellation_does_not_register_or_upload(tmp_path):
    from dsnnml.service.s3_publication_upload import publish

    repository, expected, config, _, sdk, _, _ = receipt_case(tmp_path)

    def cancel():
        raise RuntimeError("synthetic cancel")

    with Stubber(sdk), S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(RuntimeError, match="synthetic cancel"):
            publish(repository, expected=expected, config=config, store=store, cancel_check=cancel)
    assert repository.get_run_with_order("source-run") == expected
