"""Original Run settlement at the approved repository/S3 transport seam."""

import hashlib
import json
import multiprocessing
import sqlite3
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import boto3
import pytest
from botocore.config import Config
from botocore.stub import Stubber

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from dsnnml.service.s3_publication_upload import publish
from tests.service.test_s3_publication_receipts import add_read
from tests.service.test_s3_publication_repository import running_source
from tests.service.test_s3_publication_upload import add_put


def accepted_source(tmp_path, *, claimed_publishable=False):
    repository, expected, _, args, source = running_source(tmp_path)
    acceptance = dict(schema_version="2.0", criteria_version="v2", status="not_requested", publishable=False,
                      required_count=0, passed_count=0, criteria=[], optional_warning_count=0,
                      optional_warning_criteria=[], error=None)
    acceptance["publishable"] = claimed_publishable
    summary = dict(loss=0.1, acceptance=acceptance, acceptance_status="not_requested")
    (source / "card.json").write_text(json.dumps(dict(acceptance=acceptance)), encoding="utf-8")
    repository.upsert_run(dict(expected["run"], summary=summary, acceptance=acceptance, acceptance_status="not_requested"))
    intent = freeze_publication_intent(**args)
    repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                          intent=intent, config=args["config"])
    config = args["config"]
    sdk = boto3.client("s3", endpoint_url=config.profile.endpoint_url, region_name="us-east-1",
                       aws_access_key_id="synthetic", aws_secret_access_key="synthetic-not-a-secret",
                       config=Config(retries={"total_max_attempts": 1}, proxies={}))
    return repository, config, source, sdk


def upload(stub, repository, config, source, store, *, cancel_check=None):
    expected = repository.get_run_with_order("source-run")
    state = expected["run"]["s3_publication"]
    base = "models/approved/publications/" + state["intent_checksum"][7:]
    objects = {}
    for role, path, suffix in (("model", "step.onnx", "model.onnx"), ("model_card", "card.json", "model_card.json")):
        key = base + "/objects/" + suffix
        data = (source / path).read_bytes()
        add_put(stub, key, data)
        add_read(stub, key, data)
        objects[role] = dict(uri="s3://algorithm-test/" + key + "?versionId=fixed-v1",
                             size_bytes=len(data), checksum="sha256:" + hashlib.sha256(data).hexdigest())
    original = json.loads(state["intent_json"])
    manifest = dict(schema_version="s3-run-manifest-v1", qualification="storage_receipt_only",
                    storage_profile="model-output", source_run_id="source-run", order_id="order-1",
                    order_checksum=original["order_checksum"], intent_checksum=state["intent_checksum"], objects=objects)
    payload = json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    key = base + "/manifest.json"
    add_put(stub, key, payload)
    add_read(stub, base + "/objects/model.onnx")
    add_read(stub, base + "/objects/model_card.json", (source / "card.json").read_bytes())
    add_read(stub, key, payload)
    publish(repository, expected=expected, config=config, store=store, cancel_check=cancel_check)
    return base, payload


def reread(stub, base, payload, source):
    add_read(stub, base + "/objects/model.onnx")
    add_read(stub, base + "/objects/model_card.json", (source / "card.json").read_bytes())
    add_read(stub, base + "/manifest.json", payload)


def test_verified_publication_commits_run_success_without_changing_acceptance(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    original_card = (source / "card.json").read_bytes()
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        base, payload = upload(stub, repository, config, source, store)
        expected = repository.get_run_with_order("source-run")
        assert expected["run"]["status"] == "running"
        reread(stub, base, payload, source)
        result, replayed = repository.settle_publication(expected=expected, config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert replayed is False
    assert result["status"] == "succeeded"
    assert result["acceptance_status"] == "not_requested"
    assert result["acceptance"]["publishable"] is False
    assert result["summary"] == expected["run"]["summary"]
    assert result["s3_publication_settlement"]["source_verified"] is True
    assert ProductionOrderRepository(tmp_path).get_run("source-run") == result
    assert (source / "card.json").read_bytes() == original_card
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_publication_failure_closes_run_without_deleting_partial_receipts_or_bad_source(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    expected = repository.get_run_with_order("source-run")
    key = "models/approved/publications/" + expected["run"]["s3_publication"]["intent_checksum"][7:] + "/objects/model.onnx"
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        add_put(stub, key, b"abc")
        add_read(stub, key)
        stub.add_client_error("put_object", service_error_code="AccessDenied", http_status_code=403)
        with pytest.raises(S3ArtifactStoreError):
            publish(repository, expected=expected, config=config, store=store)
        stub.assert_no_pending_responses()
    # Damaged source is preserved, not silently replaced or recertified by closure.
    (source / "card.json").write_bytes(b"damaged")
    before = repository.get_run_with_order("source-run")
    result, replayed = repository.settle_publication(expected=before, config=config, outcome="failed")
    assert replayed is False and result["status"] == "failed"
    assert result["s3_publication"] == before["run"]["s3_publication"]
    assert set(result["s3_publication"]["receipts"]) == {"model"}
    assert result["s3_publication_settlement"]["stop_confirmed"] is True
    assert result["s3_publication_settlement"]["source_verified"] is False
    assert (source / "card.json").read_bytes() == b"damaged"
    assert (source / "step.onnx").read_bytes() == b"abc"
    assert ProductionOrderRepository(tmp_path).get_run("source-run") == result


def test_success_replay_rechecks_fixed_versions_without_rewriting_terminal_record(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        base, payload = upload(stub, repository, config, source, store)
        reread(stub, base, payload, source)
        first, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                config=config, store=store, outcome="succeeded")
        reread(stub, base, payload, source)
        again, replayed = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                        config=config, store=store, outcome="succeeded")
        assert replayed is True and again == first
        stub.assert_no_pending_responses()
        add_read(stub, base + "/objects/model.onnx", b"bad")
        with pytest.raises(S3ArtifactStoreError, match="bytes differ"):
            repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                          config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert repository.get_run("source-run") == first


@pytest.mark.parametrize("field", ["summary", "acceptance", "acceptance_status"])
def test_pre_upload_result_is_frozen_against_generic_writers(tmp_path, field):
    repository, _, _, sdk = accepted_source(tmp_path)
    sdk.close()
    current = repository.get_run("source-run")
    proposed = deepcopy(current)
    proposed[field] = {} if field != "acceptance_status" else "passed"
    with pytest.raises(ValueError, match="precomputed results"):
        repository.upsert_run(proposed)
    assert repository.get_run("source-run") == current


def test_generic_writer_cannot_inject_settlement_or_change_settled_terminal(tmp_path):
    repository, config, _, sdk = accepted_source(tmp_path)
    sdk.close()
    before = repository.get_run_with_order("source-run")
    with pytest.raises(ValueError, match="owning transaction"):
        repository.upsert_run(dict(before["run"], s3_publication_settlement={"outcome": "succeeded"}))
    failed, _ = repository.settle_publication(expected=before, config=config, outcome="failed")
    assert failed["s3_publication_settlement"]["stop_confirmed"] is False
    assert failed["s3_publication_settlement"]["execution_checksum"] is None
    for proposed in (dict(failed, status="running"), dict(failed, summary={}), dict(failed, error="rewritten"),
                     dict(before["run"], status="failed")):
        with pytest.raises(ValueError, match="immutable"):
            repository.upsert_run(proposed)
    repository.upsert_run(failed)
    assert repository.get_run("source-run") == failed


def test_cancel_closure_with_live_owner_does_not_claim_stop_or_authorize_success(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    sdk.close()
    before = repository.get_run_with_order("source-run")
    with repository.publication_execution(expected=before, config=config):
        running = repository.get_run("source-run")
        repository.upsert_run(dict(running, status="canceling", cancel_requested=True))
        canceled, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                    config=config, outcome="canceled")
        assert canceled["s3_publication_settlement"]["stop_confirmed"] is False
        with pytest.raises(ValueError, match="not stopped"):
            repository.confirm_publication_stopped("source-run")
    current = repository.get_run_with_order("source-run")
    assert current["run"]["s3_publication_execution"]["state"] == "returned"
    again, replayed = repository.settle_publication(expected=current, config=config, outcome="canceled")
    assert replayed is True and again == current["run"]
    assert again["s3_publication_settlement"]["stop_confirmed"] is False
    assert repository.confirm_publication_stopped("source-run")["recovery_authorized"] is False
    with pytest.raises(ValueError, match="settlement differs"):
        repository.settle_publication(expected=current, config=config, outcome="succeeded")
    assert (source / "step.onnx").read_bytes() == b"abc"


@pytest.mark.parametrize("fault", ["cancel", "source", "commit"])
def test_final_revalidation_failure_never_commits_run_success(tmp_path, fault):
    from botocore.response import StreamingBody

    from tests.service.test_s3_publication_receipts import DuringRead

    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        base, payload = upload(stub, repository, config, source, store)
        before = repository.get_run_with_order("source-run")
        add_read(stub, base + "/objects/model.onnx")
        add_read(stub, base + "/objects/model_card.json", (source / "card.json").read_bytes())

        def disturb():
            if fault == "source":
                (source / "step.onnx").write_bytes(b"bad")
            elif fault == "cancel":
                repository.upsert_run(dict(repository.get_run("source-run"), cancel_requested=True))
            else:
                with closing(repository._connect()) as connection, connection:
                    connection.execute("""CREATE TRIGGER refuse_settlement BEFORE UPDATE ON training_runs
                        WHEN json_extract(NEW.status_json, '$.s3_publication_settlement') IS NOT NULL
                        BEGIN SELECT RAISE(ABORT, 'synthetic settlement commit failure'); END""")

        stub.add_response("get_object", {"VersionId": "fixed-v1", "ContentLength": len(payload),
                          "Body": StreamingBody(DuringRead(payload, disturb), len(payload))},
                          {"Bucket": "algorithm-test", "Key": base + "/manifest.json", "VersionId": "fixed-v1"})
        with pytest.raises((ValueError, sqlite3.IntegrityError), match="changed|recheck failed|commit failure"):
            repository.settle_publication(expected=before, config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    current = repository.get_run("source-run")
    assert current["status"] == "running" and "s3_publication_settlement" not in current
    assert current["s3_publication"] == before["run"]["s3_publication"]
    assert (source / "card.json").is_file()


def test_complete_object_receipts_without_pre_upload_results_cannot_become_success(tmp_path):
    from tests.service.test_s3_publication_receipts import receipt_case
    from tests.service.test_s3_publication_upload import successful_upload

    repository, expected, config, _, sdk, key, _ = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        successful_upload(stub, expected, key)
        publish(repository, expected=expected, config=config, store=store)
        current = repository.get_run_with_order("source-run")
        with pytest.raises(ValueError, match="pre-upload result"):
            repository.settle_publication(expected=current, config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert repository.get_run_with_order("source-run") == current


def test_internal_chinese_schemas_describe_result_binding_and_failure_closure(tmp_path):
    from jsonschema import Draft202012Validator

    repository, config, _, sdk = accepted_source(tmp_path)
    sdk.close()
    root = Path(__file__).resolve().parents[2]
    publication = json.loads((root / "contracts/s3-run-publication.schema.json").read_text("utf-8"))
    current = repository.get_run_with_order("source-run")
    Draft202012Validator(publication).validate(current["run"]["s3_publication"])
    result, _ = repository.settle_publication(expected=current, config=config, outcome="failed")
    settlement = json.loads((root / "contracts/s3-publication-settlement.schema.json").read_text("utf-8"))
    validator = Draft202012Validator(settlement)
    validator.validate(result["s3_publication_settlement"])
    assert list(validator.iter_errors(dict(result["s3_publication_settlement"], outcome="succeeded")))
    assert list(validator.iter_errors(dict(result["s3_publication_settlement"], stop_confirmed=True)))


def test_real_publisher_exit_closes_failure_with_observed_stop_not_recovery_grant(tmp_path):
    from tests.service.test_s3_publication_execution import _exit_during_invocation

    repository, config, source, sdk = accepted_source(tmp_path)
    sdk.close()
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    config_path = Path(__file__).resolve().parents[2] / "contracts/examples/s3-publication-service.json"
    process = context.Process(target=_exit_during_invocation,
                              args=(str(tmp_path), str(config_path), config.sha256, child))
    try:
        process.start()
        child.close()
        assert parent.poll(15), "owned publisher did not register in time"
        assert parent.recv() == "registered"
        parent.send("exit")
        process.join(timeout=10)
        assert process.exitcode == 73
        before = repository.get_run_with_order("source-run")
        assert before["run"]["s3_publication_execution"]["state"] == "active"
        failed, replayed = repository.settle_publication(expected=before, config=config, outcome="failed")
        assert replayed is False and failed["status"] == "failed"
        assert failed["s3_publication_execution"]["state"] == "stopped"
        assert failed["s3_publication_settlement"]["stop_confirmed"] is True
        assert failed["s3_publication_settlement"]["source_verified"] is False
        assert repository.confirm_publication_stopped("source-run")["recovery_authorized"] is False
        again, replayed = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                        config=config, outcome="failed")
        assert replayed is True and again == failed
        assert (source / "step.onnx").read_bytes() == b"abc"
    finally:
        if process.pid is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        assert process.pid is None or not process.is_alive()
        parent.close()
        child.close()
        if process.pid is not None:
            process.close()


def test_different_terminal_outcome_wins_over_stale_success_verification(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        base, payload = upload(stub, repository, config, source, store)
        before = repository.get_run_with_order("source-run")
        closed = []

        def close_once():
            if not closed:
                failed, _ = repository.settle_publication(expected=before, config=config, outcome="failed")
                closed.append(failed)

        with pytest.raises(ValueError, match="authority changed"):
            repository.settle_publication(expected=before, config=config, store=store,
                                          outcome="succeeded", cancel_check=close_once)
        stub.assert_no_pending_responses()
    assert len(closed) == 1 and repository.get_run("source-run") == closed[0]
    assert closed[0]["s3_publication_settlement"]["source_verified"] is False


def test_frozen_but_invalid_acceptance_is_not_certified_by_upload(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path, claimed_publishable=True)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        upload(stub, repository, config, source, store)
        before = repository.get_run_with_order("source-run")
        with pytest.raises(ValueError, match="acceptance differs"):
            repository.settle_publication(expected=before, config=config, store=store, outcome="succeeded")
        stub.assert_no_pending_responses()
    assert repository.get_run_with_order("source-run") == before


def test_complete_receipts_followed_by_exception_require_recovery_not_success(tmp_path):
    repository, config, source, sdk = accepted_source(tmp_path)

    def interrupt_after_receipts():
        if len(repository.get_run("source-run")["s3_publication"]["receipts"]) == 3:
            raise RuntimeError("synthetic interruption after complete receipts")

    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            upload(stub, repository, config, source, store, cancel_check=interrupt_after_receipts)
        before = repository.get_run_with_order("source-run")
        assert len(before["run"]["s3_publication"]["receipts"]) == 3
        assert before["run"]["s3_publication_execution"]["outcome"] == "exception"
        with pytest.raises(ValueError, match="normal authenticated return"):
            repository.settle_publication(expected=before, config=config, store=store, outcome="succeeded")
        failed, _ = repository.settle_publication(expected=before, config=config, outcome="failed")
        assert failed["status"] == "failed" and len(failed["s3_publication"]["receipts"]) == 3
        stub.assert_no_pending_responses()
