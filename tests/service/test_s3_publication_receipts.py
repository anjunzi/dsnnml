"""Run-owned object receipts using real SQLite and a stubbed S3 SDK only."""

import io
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import boto3
import pytest
from botocore.config import Config
from botocore.response import StreamingBody
from botocore.stub import Stubber

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from dsnnml.service.s3_publication_intent import S3PublicationIntent
from tests.service.test_s3_publication_repository import running_source


def receipt_case(tmp_path):
    repository, expected, intent, args, source = running_source(tmp_path)
    repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    expected = repository.get_run_with_order("source-run")
    config = args["config"]
    sdk = boto3.client("s3", endpoint_url=config.profile.endpoint_url, region_name="us-east-1",
                       aws_access_key_id="synthetic", aws_secret_access_key="synthetic-not-a-secret",
                       config=Config(retries={"total_max_attempts": 1}, proxies={}))
    key = "models/approved/publications/" + intent.checksum[7:] + "/objects/model.onnx"
    uri = "s3://algorithm-test/" + key + "?versionId=fixed-v1"
    return repository, expected, config, source, sdk, key, uri


def add_read(stub, key, payload=b"abc", version="fixed-v1"):
    stub.add_response("get_object", {
        "VersionId": version, "ContentLength": len(payload),
        "Body": StreamingBody(io.BytesIO(payload), len(payload)),
    }, {"Bucket": "algorithm-test", "Key": key, "VersionId": version})


def test_verified_version_receipt_survives_reopen_without_marking_run_success(tmp_path):
    repository, expected, config, source, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, replayed = repository.record_publication_object(
            expected=expected, config=config, store=store, role="model", uri=uri,
        )
        stub.assert_no_pending_responses()
    assert replayed is False and recorded["status"] == "running"
    state = recorded["s3_publication"]
    assert state["phase"] == "prepared"
    assert state["receipts"] == {"model": {
        "uri": uri, "size_bytes": 3,
        "checksum": "sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    }}
    assert ProductionOrderRepository(tmp_path).get_run("source-run") == recorded
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_receipt_replay_rechecks_the_known_version_without_replacing_other_evidence(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        first, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        add_read(stub, key)
        again, replayed = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        assert replayed is True and again == first
        stub.assert_no_pending_responses()


def test_stale_status_write_preserves_receipts_committed_after_its_snapshot(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
    repository.upsert_run(dict(expected["run"], status="failed", error="synthetic later failure"))
    assert repository.get_run("source-run")["s3_publication"] == recorded["s3_publication"]
    assert repository.get_run("source-run")["status"] == "failed"


def test_intent_registration_replay_never_erases_accumulated_object_receipts(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
    old = deepcopy(expected)
    original = old["run"].pop("s3_publication")
    again, replayed = repository.register_publication_intent(
        expected=old, intent=S3PublicationIntent(original["intent_json"].encode("utf-8")), config=config,
    )
    assert replayed is True and again == recorded


@pytest.mark.parametrize("fault", ["unversioned", "null_version", "new_key", "other_bucket", "extra_query", "fragment", "duplicate_version", "noncanonical_version", "role", "profile"])
def test_wrong_receipt_identity_rejected_before_contacting_s3(tmp_path, fault):
    repository, expected, config, _, sdk, _, uri = receipt_case(tmp_path)
    proposed = {
        "unversioned": uri.split("?")[0], "null_version": uri.replace("fixed-v1", "null"),
        "new_key": uri.replace("model.onnx", "another.onnx"), "other_bucket": uri.replace("algorithm-test", "other-bucket"),
        "extra_query": uri + "&signature=synthetic", "fragment": uri + "#extra",
        "duplicate_version": uri + "&versionId=fixed-v2", "noncanonical_version": uri.replace("fixed-v1", "fixed%2Dv1"),
    }.get(fault, uri)
    role = "checkpoint" if fault == "role" else "model"
    profile = replace(config.profile, endpoint_url="https://different.example.invalid") if fault == "profile" else config.profile
    with Stubber(sdk), S3RemoteArtifactStore(profile, client=sdk) as store:
        with pytest.raises(ValueError, match="publication"):
            repository.record_publication_object(expected=expected, config=config, store=store, role=role, uri=proposed)
    assert repository.get_run_with_order("source-run") == expected


@pytest.mark.parametrize("fault", ["same_size_changed_bytes", "wrong_size", "denied"])
def test_failed_readback_keeps_prior_receipt_and_local_files(tmp_path, fault):
    repository, expected, config, source, sdk, key, uri = receipt_case(tmp_path)
    card_key = key.replace("model.onnx", "model_card.json")
    card_uri = uri.replace("model.onnx", "model_card.json")
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        if fault == "denied":
            stub.add_client_error("get_object", "AccessDenied", "synthetic-private-detail", http_status_code=403,
                                  expected_params={"Bucket": "algorithm-test", "Key": card_key, "VersionId": "fixed-v1"})
        else:
            add_read(stub, card_key, b"[]" if fault == "same_size_changed_bytes" else b"too long")
        with pytest.raises(S3ArtifactStoreError) as caught:
            repository.record_publication_object(expected=expected, config=config, store=store, role="model_card", uri=card_uri)
        assert "private-detail" not in str(caught.value)
        assert repository.get_run("source-run") == recorded
        add_read(stub, card_key, b"{}")
        completed, replayed = repository.record_publication_object(expected=expected, config=config, store=store, role="model_card", uri=card_uri)
        assert not replayed and completed["status"] == "running"
        assert completed["s3_publication"]["receipts"]["model"] == recorded["s3_publication"]["receipts"]["model"]
        assert set(completed["s3_publication"]["receipts"]) == {"model", "model_card"}
        stub.assert_no_pending_responses()
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert (source / "card.json").read_bytes() == b"{}"


def test_known_version_cannot_be_replaced_even_when_new_version_would_have_same_bytes(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        with pytest.raises(ValueError, match="version is immutable"):
            repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri.replace("fixed-v1", "fixed-v2"))
        stub.assert_no_pending_responses()
    assert repository.get_run("source-run") == recorded


def test_even_recorded_receipt_is_fully_read_again_and_failure_keeps_original_receipt(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        add_read(stub, key, b"bad")
        with pytest.raises(S3ArtifactStoreError, match="bytes differ"):
            repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        stub.assert_no_pending_responses()
    assert repository.get_run("source-run") == recorded


@pytest.mark.parametrize("fault", ["size_bool", "checksum", "version", "extra_role", "unknown_field", "stopped"])
def test_forged_observation_or_stopped_run_cannot_write_receipts(tmp_path, fault):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        snapshot = repository.get_run_with_order("source-run")
        state = snapshot["run"]["s3_publication"]
        if fault == "size_bool":
            state["receipts"]["model"]["size_bytes"] = True
        elif fault == "checksum":
            state["receipts"]["model"]["checksum"] = "sha256:" + "f" * 64
        elif fault == "version":
            state["receipts"]["model"]["uri"] = uri.replace("fixed-v1", "fixed-v2")
        elif fault == "extra_role":
            state["receipts"]["checkpoint"] = deepcopy(state["receipts"]["model"])
        elif fault == "unknown_field":
            state["approved"] = True
        else:
            repository.upsert_run(dict(recorded, status="failed"))
        before = repository.get_run("source-run")
        with pytest.raises(ValueError):
            repository.record_publication_object(expected=snapshot, config=config, store=store, role="model", uri=uri)
        stub.assert_no_pending_responses()
    assert repository.get_run("source-run") == before


class DuringRead(io.BytesIO):
    """External S3 body failure window; the application still uses its real reader."""

    def __init__(self, payload, action):
        super().__init__(payload)
        self.action = action

    def read(self, size=-1):
        if self.action is not None:
            action, self.action = self.action, None
            action()
        return super().read(size)


@pytest.mark.parametrize("fault", ["canceling", "failed", "source_changed", "commit_failure", "none"])
def test_network_read_holds_no_write_lock_and_rechecks_source_before_commit(tmp_path, fault):
    repository, expected, config, source, sdk, key, uri = receipt_case(tmp_path)
    unlocked = []

    def during_read():
        with closing(sqlite3.connect(repository.db_path, timeout=0)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            unlocked.append(True)
            if fault == "commit_failure":
                connection.execute("CREATE TRIGGER refuse_receipt BEFORE UPDATE ON training_runs "
                                   "BEGIN SELECT RAISE(ABORT, 'synthetic receipt commit failure'); END")
        if fault in {"canceling", "failed"}:
            repository.upsert_run(dict(expected["run"], status=fault))
        elif fault == "source_changed":
            (source / "step.onnx").write_bytes(b"bad")

    body = DuringRead(b"abc", during_read)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        stub.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": 3,
                          "Body": StreamingBody(body, 3)}, {"Bucket": "algorithm-test", "Key": key, "VersionId": "fixed-v1"})
        if fault == "none":
            repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
        else:
            error_type = sqlite3.IntegrityError if fault == "commit_failure" else ValueError
            with pytest.raises(error_type):
                repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
            assert repository.get_run("source-run")["s3_publication"] == expected["run"]["s3_publication"]
        stub.assert_no_pending_responses()
    assert unlocked == [True] and body.closed
    assert (source / "step.onnx").read_bytes() == (b"bad" if fault == "source_changed" else b"abc")


def test_cancellation_after_readback_does_not_commit_a_receipt(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    canceled = []

    def check():
        if canceled:
            raise RuntimeError("synthetic canceled")

    body = DuringRead(b"abc", lambda: canceled.append(True))
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        stub.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": 3,
                          "Body": StreamingBody(body, 3)}, {"Bucket": "algorithm-test", "Key": key, "VersionId": "fixed-v1"})
        with pytest.raises(RuntimeError, match="synthetic canceled"):
            repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri, cancel_check=check)
        stub.assert_no_pending_responses()
    assert body.closed and repository.get_run_with_order("source-run") == expected


@pytest.mark.parametrize("mode", ["same_version", "different_versions", "different_roles"])
def test_concurrent_receipts_merge_only_compatible_fixed_versions(tmp_path, mode):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    sdk.close()
    barrier = threading.Barrier(2)

    def record(which):
        role = "model_card" if mode == "different_roles" and which else "model"
        version = "fixed-v2" if mode == "different_versions" and which else "fixed-v1"
        selected_key = key.replace("model.onnx", "model_card.json") if role == "model_card" else key
        selected_uri = uri.replace(key, selected_key).replace("fixed-v1", version)
        local_sdk = boto3.client("s3", endpoint_url=config.profile.endpoint_url, region_name="us-east-1",
                                 aws_access_key_id="synthetic", aws_secret_access_key="synthetic-not-a-secret",
                                 config=Config(retries={"total_max_attempts": 1}, proxies={}))
        payload = b"{}" if role == "model_card" else b"abc"
        body = DuringRead(payload, lambda: barrier.wait(timeout=10))
        with Stubber(local_sdk) as stub, S3RemoteArtifactStore(config.profile, client=local_sdk) as store:
            stub.add_response("get_object", {"VersionId": version, "ContentLength": len(payload),
                              "Body": StreamingBody(body, len(payload))},
                              {"Bucket": "algorithm-test", "Key": selected_key, "VersionId": version})
            try:
                return repository.record_publication_object(expected=expected, config=config, store=store, role=role, uri=selected_uri)
            except ValueError as error:
                return error
            finally:
                stub.assert_no_pending_responses()

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(record, which) for which in (0, 1)]
        results = [future.result(timeout=20) for future in futures]
    successes = [value for value in results if isinstance(value, tuple)]
    assert len(successes) == (1 if mode == "different_versions" else 2)
    assert sum(replayed for _, replayed in successes) == (1 if mode == "same_version" else 0)
    receipts = repository.get_run("source-run")["s3_publication"]["receipts"]
    assert set(receipts) == ({"model", "model_card"} if mode == "different_roles" else {"model"})
    assert all(receipt == receipts[role] for run, _ in successes for role, receipt in run["s3_publication"]["receipts"].items())


def test_internal_run_receipt_schema_does_not_assert_publication_success(tmp_path):
    import jsonschema

    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_read(stub, key)
        recorded, _ = repository.record_publication_object(expected=expected, config=config, store=store, role="model", uri=uri)
    path = Path(__file__).resolve().parents[2] / "contracts/s3-run-publication.schema.json"
    schema = json.loads(path.read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    state = recorded["s3_publication"]
    validator.validate(expected["run"]["s3_publication"])
    validator.validate(state)
    for field, value in (("phase", "succeeded"), ("contract", "unknown"), ("approved", True)):
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(dict(state, **{field: value}))
    bad = deepcopy(state)
    bad["receipts"]["checkpoint"] = bad["receipts"]["model"]
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(bad)
