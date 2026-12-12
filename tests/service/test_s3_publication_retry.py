"""Publication-only new Run registration/execution through repository and S3."""

import hashlib
import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
from botocore.stub import Stubber

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from dsnnml.service.s3_publication_upload import publish
from tests.service.test_s3_publication_receipts import add_read
from tests.service.test_s3_publication_settlement import accepted_source, reread, upload
from tests.service.test_s3_publication_upload import add_put


def failed_root(stub, repository, config, store):
    before = repository.get_run_with_order("source-run")
    base = "models/approved/publications/" + before["run"]["s3_publication"]["intent_checksum"][7:]
    key = base + "/objects/model.onnx"
    add_put(stub, key, b"abc")
    add_read(stub, key)
    stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
    with pytest.raises(S3ArtifactStoreError):
        publish(repository, expected=before, config=config, store=store)
    repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=config, outcome="failed")
    return repository.get_run_with_order("source-run"), base


def test_new_retry_registers_original_files_and_fixed_receipts_without_dispatch(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    original_card = (source / "card.json").read_bytes()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, replayed = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        stub.assert_no_pending_responses()
    assert replayed is False and pending["status"] == "pending"
    assert pending["source_job_id"] == "source-run" and pending["root_job_id"] == "source-run"
    assert pending["attempt"] == 2
    assert pending["internal_execution_contract"] == "s3-publication-retry-v1"
    assert pending["s3_publication"] == before["run"]["s3_publication"]
    assert pending["summary"] == before["run"]["summary"]
    assert "s3_publication_execution" not in pending
    assert "s3_publication_settlement" not in pending
    assert ProductionOrderRepository(tmp_path).get_run("publish-retry-1") == pending
    assert repository.get_run_with_order("source-run") == before
    assert (source / "card.json").read_bytes() == original_card
    assert not (tmp_path / "publish-retry-1").exists()


def remaining_upload(stub, before, base, source, *, unconfirmed_model=False):
    # Dispatch revalidates the previously confirmed model; the active uploader
    # then independently reads it again instead of creating another version.
    if unconfirmed_model:
        add_put(stub, base + "/objects/model.onnx", b"abc", conflict=True)
    else:
        add_read(stub, base + "/objects/model.onnx")
    add_read(stub, base + "/objects/model.onnx")
    card = (source / "card.json").read_bytes()
    key = base + "/objects/model_card.json"
    add_put(stub, key, card)
    add_read(stub, key, card)
    objects = dict(before["run"]["s3_publication"]["receipts"])
    if unconfirmed_model:
        objects["model"] = dict(uri="s3://algorithm-test/" + base + "/objects/model.onnx?versionId=fixed-v1", size_bytes=3,
                                checksum="sha256:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    objects["model_card"] = dict(uri="s3://algorithm-test/" + key + "?versionId=fixed-v1", size_bytes=len(card),
                                checksum="sha256:" + hashlib.sha256(card).hexdigest())
    intent = json.loads(before["run"]["s3_publication"]["intent_json"])
    manifest = dict(schema_version="s3-run-manifest-v1", qualification="storage_receipt_only", storage_profile="model-output",
                    source_run_id="source-run", order_id="order-1", order_checksum=intent["order_checksum"],
                    intent_checksum=before["run"]["s3_publication"]["intent_checksum"], objects=objects)
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    add_put(stub, base + "/manifest.json", payload)
    reread(stub, base, payload, source)
    return payload


def test_new_retry_publishes_only_missing_roles_and_settles_using_original_files(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    original_card = (source / "card.json").read_bytes()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        payload = remaining_upload(stub, before, base, source)
        result = publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        assert result["status"] == "running"
        assert result["s3_publication_execution"]["outcome"] == "normal"
        reread(stub, base, payload, source)
        completed, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                     config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert completed["status"] == "succeeded"
    assert completed["s3_publication_retry"]["phase"] == "started"
    assert completed["s3_publication"]["receipts"]["model"] == before["run"]["s3_publication"]["receipts"]["model"]
    assert repository.get_run_with_order("source-run") == before
    assert (source / "card.json").read_bytes() == original_card
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert not (tmp_path / pending["job_id"]).exists()


@pytest.mark.parametrize("change", ["phase", "parent", "origin", "chain", "running"])
def test_generic_writers_cannot_rebind_or_start_pending_publication_retry(tmp_path, change):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        proposed = deepcopy(pending)
        proposed["status"] = "failed"
        if change == "running":
            proposed["status"] = "running"
        elif change == "phase":
            proposed["s3_publication_retry"]["phase"] = "started"
        elif change == "chain":
            proposed["s3_publication_retry"]["ancestors"] = []
        else:
            proposed["s3_publication_retry"]["source_run_id" if change == "parent" else "origin_run_id"] = "forged"
        with pytest.raises(ValueError, match="publication"):
            repository.upsert_run(proposed)
        repository.upsert_run(pending)
        stub.assert_no_pending_responses()
    assert repository.get_run(pending["job_id"]) == pending


def test_generic_writer_cannot_inject_a_publication_retry_contract(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    for payload in ({"internal_execution_contract": "s3-publication-retry-v1"}, {"s3_publication_retry": {"phase": "pending"}}):
        with pytest.raises(ValueError, match="publication"):
            repository.upsert_run(dict(job_id="forged", status="pending", **payload))
    assert repository.list_runs() == []


def test_three_generations_reuse_original_files_and_keep_all_ancestor_observations(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        root, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        second, _ = repository.reserve_publication_retry(source=root, job_id="publish-retry-1", config=config, store=store)
        # Dispatch and known receipt readback precede another card failure.
        add_read(stub, base + "/objects/model.onnx")
        add_read(stub, base + "/objects/model.onnx")
        stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises(S3ArtifactStoreError):
            publish(repository, expected=repository.get_run_with_order(second["job_id"]), config=config, store=store)
        repository.settle_publication(expected=repository.get_run_with_order(second["job_id"]), config=config, outcome="failed")
        middle = repository.get_run_with_order(second["job_id"])
        add_read(stub, base + "/objects/model.onnx")
        third, _ = repository.reserve_publication_retry(source=middle, job_id="publish-retry-2", config=config, store=store)
        assert third["attempt"] == 3
        assert [item["run_id"] for item in third["s3_publication_retry"]["ancestors"]] == [second["job_id"], "source-run"]
        payload = remaining_upload(stub, root, base, source)
        publish(repository, expected=repository.get_run_with_order(third["job_id"]), config=config, store=store)
        reread(stub, base, payload, source)
        completed, _ = repository.settle_publication(expected=repository.get_run_with_order(third["job_id"]),
                                                     config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert completed["status"] == "succeeded" and completed["attempt"] == 3
    assert completed["s3_publication"]["intent_json"] == root["run"]["s3_publication"]["intent_json"]
    assert completed["s3_publication"]["result_checksum"] == root["run"]["s3_publication"]["result_checksum"]
    assert repository.get_run_with_order("source-run") == root
    assert repository.get_run_with_order(second["job_id"]) == middle
    assert not (tmp_path / third["job_id"]).exists()


@pytest.mark.parametrize("fault", ["parent", "file", "cancel", "permission"])
def test_queued_retry_rechecks_sources_and_permissions_before_start_or_put(tmp_path, fault):
    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        if fault == "parent":
            changed = deepcopy(before["run"])
            changed["error"] = "tampered original evidence"
            with closing(repository._connect()) as connection, connection:
                connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?", (json.dumps(changed), "source-run"))
        elif fault == "file":
            (source / "step.onnx").write_bytes(b"bad")
        elif fault == "cancel":
            repository.upsert_run(dict(pending, cancel_requested=True))
        else:
            stub.add_client_error("get_object", service_error_code="AccessDenied", http_status_code=403)
        diagnostics = {
            "parent": "ancestor identity changed",
            "file": "recheck failed",
            "cancel": "unused pending gate",
            "permission": "S3 fixed-version read failed",
        }
        with patch.object(sdk, "get_object", wraps=sdk.get_object) as reads:
            with pytest.raises((ValueError, S3ArtifactStoreError), match=diagnostics[fault]):
                publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
            assert reads.call_count == (1 if fault == "permission" else 0)
            if fault == "permission":
                reads.assert_called_once_with(Bucket="algorithm-test", Key=base + "/objects/model.onnx", VersionId="fixed-v1")
        stub.assert_no_pending_responses()
    current = repository.get_run(pending["job_id"])
    assert current["status"] == "pending"
    assert current["s3_publication_retry"]["phase"] == "pending"
    assert "s3_publication_execution" not in current


def test_idempotency_and_exclusive_tip_never_create_competing_publishers(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    key = "client-once"
    job_id = "retry-" + hashlib.sha256(("source-run\0" + key).encode()).hexdigest()[:20]
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        first, _ = repository.reserve_publication_retry(source=before, job_id=job_id, config=config, store=store, idempotency_key=key)
        add_read(stub, base + "/objects/model.onnx")
        again, replayed = repository.reserve_publication_retry(source=before, job_id=job_id, config=config, store=store, idempotency_key=key)
        assert replayed is True and again == first
        add_read(stub, base + "/objects/model.onnx")
        with pytest.raises(ValueError, match="exclusive order tip"):
            repository.reserve_publication_retry(source=before, job_id="another-publisher", config=config, store=store)
        stub.assert_no_pending_responses()
    assert repository.get_run("another-publisher") is None


def test_failed_undispatched_new_run_can_continue_without_backfilling_a_process(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        repository.upsert_run(dict(pending, status="failed", error="synthetic queue failure"))
        repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]), config=config, outcome="failed")
        queued_failure = repository.get_run_with_order(pending["job_id"])
        assert "s3_publication_execution" not in queued_failure["run"]
        add_read(stub, base + "/objects/model.onnx")
        third, _ = repository.reserve_publication_retry(source=queued_failure, job_id="publish-retry-2", config=config, store=store)
        stub.assert_no_pending_responses()
    assert third["status"] == "pending" and third["attempt"] == 3
    assert repository.get_run_with_order(pending["job_id"]) == queued_failure


def test_stale_pending_cancellation_preserves_the_actual_started_gate(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        add_read(stub, base + "/objects/model.onnx")
        with repository.publication_execution(expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store):
            repository.upsert_run(dict(pending, status="canceling", cancel_requested=True))
            current = repository.get_run(pending["job_id"])
            assert current["status"] == "canceling"
            assert current["s3_publication_retry"]["phase"] == "started"
            assert current["s3_publication_execution"]["state"] == "active"
        canceled, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]), config=config, outcome="canceled")
        assert canceled["status"] == "canceled"
        stub.assert_no_pending_responses()


@pytest.mark.parametrize("state", ["missing", "live"])
def test_unproven_original_publisher_never_creates_a_retry(tmp_path, state):
    from contextlib import nullcontext

    repository, config, _, sdk = accepted_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    owner = repository.publication_execution(expected=before, config=config) if state == "live" else nullcontext()
    with Stubber(sdk), S3RemoteArtifactStore(config.profile, client=sdk) as store, owner:
        repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=config, outcome="failed")
        with pytest.raises(ValueError, match="not stopped|missing|no historical"):
            repository.reserve_publication_retry(source=repository.get_run_with_order("source-run"),
                                                  job_id="refused", config=config, store=store)
    assert repository.get_run("refused") is None


@pytest.mark.parametrize("delta", [-1, 1])
def test_retry_cannot_increase_or_change_original_publication_budget(tmp_path, delta):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, _ = failed_root(stub, repository, config, store)
        changed_config = replace(config, profile=replace(config.profile, max_publication_bytes=config.profile.max_publication_bytes + delta))
        changed_store = S3RemoteArtifactStore(changed_config.profile, client=sdk)
        with pytest.raises(ValueError, match="recheck failed"):
            repository.reserve_publication_retry(source=before, job_id="changed-budget", config=changed_config, store=changed_store)
        stub.assert_no_pending_responses()
    assert repository.get_run("changed-budget") is None


def test_internal_retry_schema_describes_new_gate_without_claiming_recovery_by_json(tmp_path):
    from jsonschema import Draft202012Validator

    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=before, job_id="publish-retry-1", config=config, store=store)
        stub.assert_no_pending_responses()
    path = Path(__file__).resolve().parents[2] / "contracts/s3-publication-retry.schema.json"
    validator = Draft202012Validator(json.loads(path.read_text("utf-8")))
    validator.validate(pending["s3_publication_retry"])
    assert list(validator.iter_errors(dict(pending["s3_publication_retry"], phase="trusted_by_client")))
    assert list(validator.iter_errors(dict(pending["s3_publication_retry"], ancestors=[])))


def test_concurrent_reservations_allow_exactly_one_new_order_tip(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import boto3
    from botocore.config import Config
    from botocore.response import StreamingBody

    from tests.service.test_s3_publication_receipts import DuringRead

    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        before, base = failed_root(stub, repository, config, store)
        stub.assert_no_pending_responses()
    barrier = threading.Barrier(2)

    def reserve_one(job_id):
        client = boto3.client("s3", endpoint_url=config.profile.endpoint_url, region_name="us-east-1",
                              aws_access_key_id="synthetic", aws_secret_access_key="synthetic-not-a-secret",
                              config=Config(retries={"total_max_attempts": 1}, proxies={}))
        with Stubber(client) as responses, S3RemoteArtifactStore(config.profile, client=client) as transport:
            responses.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": 3,
                                    "Body": StreamingBody(DuringRead(b"abc", lambda: barrier.wait(timeout=10)), 3)},
                                   {"Bucket": "algorithm-test", "Key": base + "/objects/model.onnx", "VersionId": "fixed-v1"})
            try:
                result, _ = repository.reserve_publication_retry(source=before, job_id=job_id, config=config, store=transport)
                outcome = result["job_id"]
            except ValueError as exc:
                assert "exclusive order tip" in str(exc)
                outcome = "refused"
            responses.assert_no_pending_responses()
            return outcome

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(reserve_one, ["publisher-a", "publisher-b"]))
    assert outcomes.count("refused") == 1
    assert len(repository.list_runs()) == 2
    assert repository.get_run_with_order("source-run") == before


def test_complete_original_receipts_recover_with_get_only_and_no_new_versions(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)

    def interrupted():
        if len(repository.get_run("source-run")["s3_publication"]["receipts"]) == 3:
            raise RuntimeError("synthetic late interruption")

    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(RuntimeError, match="late interruption"):
            upload(stub, repository, config, source, store, cancel_check=interrupted)
        original = repository.get_run_with_order("source-run")
        payload = repository.publication_manifest(expected=original, config=config)
        base = "models/approved/publications/" + original["run"]["s3_publication"]["intent_checksum"][7:]
        repository.settle_publication(expected=original, config=config, outcome="failed")
        failed = repository.get_run_with_order("source-run")
        reread(stub, base, payload, source)
        pending, _ = repository.reserve_publication_retry(source=failed, job_id="publish-retry-1", config=config, store=store)
        reread(stub, base, payload, source)  # queued dispatch
        add_read(stub, base + "/objects/model.onnx")
        add_read(stub, base + "/objects/model_card.json", (source / "card.json").read_bytes())
        reread(stub, base, payload, source)  # existing manifest receipt
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        reread(stub, base, payload, source)
        completed, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                     config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert completed["status"] == "succeeded"
    assert completed["s3_publication"] == failed["run"]["s3_publication"]
    assert repository.get_run_with_order("source-run") == failed


def test_unrecorded_remote_success_is_reconciled_under_original_conditional_key(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    with closing(repository._connect()) as connection, connection:
        connection.execute("""CREATE TRIGGER refuse_original_receipt BEFORE UPDATE ON training_runs
            WHEN NEW.job_id = 'source-run' AND json_extract(NEW.status_json, '$.s3_publication.receipts.model') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic original receipt commit failure'); END""")
    original = repository.get_run_with_order("source-run")
    base = "models/approved/publications/" + original["run"]["s3_publication"]["intent_checksum"][7:]
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_put(stub, base + "/objects/model.onnx", b"abc")
        add_read(stub, base + "/objects/model.onnx")
        with pytest.raises(sqlite3.IntegrityError, match="original receipt commit failure"):
            publish(repository, expected=original, config=config, store=store)
        repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=config, outcome="failed")
        failed = repository.get_run_with_order("source-run")
        assert failed["run"]["s3_publication"]["receipts"] == {}
        pending, _ = repository.reserve_publication_retry(source=failed, job_id="publish-retry-1", config=config, store=store)
        payload = remaining_upload(stub, failed, base, source, unconfirmed_model=True)
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        reread(stub, base, payload, source)
        completed, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                     config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert completed["status"] == "succeeded"
    assert completed["s3_publication"]["receipts"]["model"]["uri"].endswith("?versionId=fixed-v1")
    assert repository.get_run_with_order("source-run") == failed


def test_erased_started_journal_cannot_masquerade_as_never_dispatched(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        root, base = failed_root(stub, repository, config, store)
        add_read(stub, base + "/objects/model.onnx")
        pending, _ = repository.reserve_publication_retry(source=root, job_id="publish-retry-1", config=config, store=store)
        add_read(stub, base + "/objects/model.onnx")
        with repository.publication_execution(expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store):
            repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]), config=config, outcome="failed")
        changed = repository.get_run(pending["job_id"])
        assert changed["s3_publication_settlement"]["stop_confirmed"] is False
        assert changed["s3_publication_settlement"]["execution_checksum"] is not None
        changed["s3_publication_retry"]["phase"] = "pending"
        changed.pop("s3_publication_execution")
        with closing(repository._connect()) as connection, connection:
            connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?", (json.dumps(changed), pending["job_id"]))
        calls = []
        sdk.meta.events.register("before-parameter-build.s3.GetObject", lambda **kwargs: calls.append("get"))
        add_read(stub, base + "/objects/model.onnx")  # A forbidden contact must not consume this response.
        with pytest.raises(ValueError, match="missing|no historical|erased"):
            repository.reserve_publication_retry(source=repository.get_run_with_order(pending["job_id"]),
                                                  job_id="must-not-start", config=config, store=store)
        assert calls == []
    assert repository.get_run("must-not-start") is None
