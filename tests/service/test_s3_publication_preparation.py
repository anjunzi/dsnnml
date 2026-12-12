"""Preparation evidence protections through the existing Run repository seam."""

from copy import deepcopy

import pytest

from dsnnml.service.order_repository import OrderConflictError, _fingerprint
from tests.service.test_s3_publication_repository import running_source


def required_source(tmp_path):
    repository, expected, _, args, source = running_source(tmp_path)
    required = dict(contract="s3-service-prepared-publication-v1", config_sha256=args["config"].sha256)
    acceptance = dict(status="not_requested", publishable=False, items=[])
    run = dict(expected["run"], s3_publication_required=required,
               summary=dict(acceptance=acceptance, acceptance_status="not_requested"),
               acceptance=acceptance, acceptance_status="not_requested")
    repository.upsert_run(run)
    return repository, expected, run, args, source


def test_preparation_owner_is_persisted_before_intent_and_proves_its_return(tmp_path):
    from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    repository, _, run, args, source = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=intent, config=args["config"]):
        observed = ReadOnlyRunRepository(repository.db_path).get_run_with_order("source-run")["run"]
        assert observed["s3_publication_preparation"]["state"] == "active"
        assert observed["s3_publication_preparation"]["intent_checksum"] == intent.checksum
        assert "s3_publication" not in observed
        with pytest.raises(OrderConflictError, match="not stopped"):
            repository.confirm_publication_preparation_stopped("source-run")
    reopened = ProductionOrderRepository(tmp_path)
    observed = reopened.get_run("source-run")
    assert observed["s3_publication_preparation"]["state"] == "returned"
    assert observed["s3_publication_preparation"]["outcome"] == "normal"
    proof = reopened.confirm_publication_preparation_stopped("source-run")
    assert proof["method"] == "owner_return" and proof["recovery_authorized"] is False
    assert proof["scope"] == "recorded_preparer_process_only"
    assert observed["status"] == run["status"] == "running"
    assert "s3_publication_execution" not in observed
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_stale_failure_preserves_preparation_marker_and_accepted_results(tmp_path):
    repository, before, required, _, source = required_source(tmp_path)
    repository.upsert_run(dict(before["run"], status="failed", error="preparation interrupted"))
    failed = repository.get_run("source-run")
    assert failed["status"] == "failed"
    assert failed["s3_publication_required"] == required["s3_publication_required"]
    for name in ("summary", "acceptance", "acceptance_status"):
        assert failed[name] == required[name]
    assert "s3_publication" not in failed
    assert "s3_publication_execution" not in failed
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_pre_intent_failure_cannot_reserve_ordinary_training_retry(tmp_path):
    repository, _, run, _, _ = required_source(tmp_path)
    repository.upsert_run(dict(run, status="failed"))
    source = repository.get_run_with_order("source-run")
    pending = dict(job_id="retry-child", order_id="order-1", status="pending", source_job_id="source-run",
        root_job_id="source-run", attempt=2, retry_reason="publication", retry_idempotency_key="",
        retry_request_fingerprint=_fingerprint(dict(source_job_id="source-run", reason="publication")))
    with pytest.raises(OrderConflictError, match="publication"):
        repository.reserve_retry(source=source, initial_run=pending)
    assert repository.get_run("retry-child") is None
    assert repository.get_run_with_order("source-run") == source


@pytest.mark.parametrize("change", ["config", "summary", "acceptance", "success", "pending", "device", "order", "root"])
def test_preparation_evidence_cannot_be_rebound_or_report_success(tmp_path, change):
    repository, _, run, _, _ = required_source(tmp_path)
    altered = deepcopy(run)
    if change == "config":
        altered["s3_publication_required"]["config_sha256"] = "0" * 64
    elif change == "summary":
        altered["summary"]["fabricated"] = True
    elif change == "acceptance":
        altered["acceptance"]["publishable"] = True
    elif change in {"success", "pending"}:
        altered["status"] = "succeeded" if change == "success" else "pending"
    elif change == "device":
        altered["device"] = "cuda"
    elif change == "order":
        altered["order_id"] = "different-order"
    else:
        altered["root_job_id"] = "other-root"
    with pytest.raises(OrderConflictError, match="publication"):
        repository.upsert_run(altered)
    assert repository.get_run("source-run") == run


def test_status_writer_cannot_inject_preparation_owner(tmp_path):
    repository, _, run, _, _ = required_source(tmp_path)
    with pytest.raises(OrderConflictError, match="preparation"):
        repository.upsert_run(dict(run, s3_publication_preparation={"state": "returned"}))
    assert "s3_publication_preparation" not in repository.get_run("source-run")


@pytest.mark.parametrize("change", ["state", "nonce", "owner", "thread_id", "intent_json", "binding"])
def test_status_writer_cannot_close_or_replace_preparer(tmp_path, change):
    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    repository, _, _, args, _ = required_source(tmp_path)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=freeze_publication_intent(**args), config=args["config"]):
        observed = repository.get_run("source-run")
        altered = deepcopy(observed)
        altered["s3_publication_preparation"][change] = "forged"
        with pytest.raises(OrderConflictError, match="preparation"):
            repository.upsert_run(altered)
        assert repository.get_run("source-run") == observed


def test_stale_failure_retains_preparer_exception_not_fake_publisher_proof(tmp_path):
    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    repository, _, run, args, _ = required_source(tmp_path)
    with pytest.raises(RuntimeError, match="owned failure"):
        with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                                intent=freeze_publication_intent(**args), config=args["config"]):
            raise RuntimeError("owned failure")
    before = repository.get_run("source-run")
    assert before["s3_publication_preparation"]["outcome"] == "exception"
    repository.upsert_run(dict(run, status="failed"))
    assert repository.get_run("source-run")["s3_publication_preparation"] == before["s3_publication_preparation"]
    assert repository.confirm_publication_preparation_stopped("source-run")["method"] == "owner_return"
    with pytest.raises(OrderConflictError, match="execution"):
        repository.confirm_publication_stopped("source-run")


def _exit_inside_preparation(root, config, payload):
    import os

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_publication_intent import S3PublicationIntent

    repository = ProductionOrderRepository(root)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=S3PublicationIntent(payload), config=config):
        os._exit(73)


def test_actual_owned_preparer_exit_is_observed_without_inventing_publisher(tmp_path):
    import multiprocessing

    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    repository, _, _, args, _ = required_source(tmp_path)
    process = multiprocessing.get_context("spawn").Process(target=_exit_inside_preparation,
        args=(tmp_path, args["config"], freeze_publication_intent(**args).payload))
    process.start()
    try:
        process.join(timeout=20)
        assert process.exitcode == 73
        before = repository.get_run("source-run")
        assert before["s3_publication_preparation"]["state"] == "active"
        fact = repository.confirm_publication_preparation_stopped("source-run")
        assert fact["method"] == "process_exit" and fact["recovery_authorized"] is False
        observed = repository.get_run("source-run")
        assert observed["s3_publication_preparation"]["state"] == "stopped"
        assert observed["status"] == "running" and "s3_publication_execution" not in observed
        assert repository.confirm_publication_preparation_stopped("source-run") == fact
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive(), "owned preparation test process did not stop"
        process.close()


@pytest.mark.parametrize("change", ["failed", "canceling", "cancel_requested", "wrong_config", "damaged_source", "stale"])
def test_preparation_registration_refuses_invalid_source_without_adding_proof(tmp_path, change):
    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    repository, _, run, args, source = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    expected = repository.get_run_with_order("source-run")
    if change in {"failed", "canceling"}:
        repository.upsert_run(dict(run, status=change))
        expected = repository.get_run_with_order("source-run")
    elif change == "cancel_requested":
        repository.upsert_run(dict(run, cancel_requested=True))
        expected = repository.get_run_with_order("source-run")
    elif change == "wrong_config":
        from dataclasses import replace

        args["config"] = replace(args["config"], sha256="0" * 64)
    elif change == "damaged_source":
        (source / "step.onnx").write_bytes(b"bad")
    else:
        repository.upsert_run(dict(run, observation="newer"))
    before = repository.get_run_with_order("source-run")
    with pytest.raises(ValueError):
        with repository.publication_preparation(expected=expected, intent=intent, config=args["config"]):
            raise AssertionError("invalid preparer was admitted")
    assert repository.get_run_with_order("source-run") == before
    assert "s3_publication_preparation" not in before["run"]


def test_missing_preparation_never_gains_stop_proof(tmp_path):
    repository, _, _, _, _ = required_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    with pytest.raises(OrderConflictError, match="no historical backfill"):
        repository.confirm_publication_preparation_stopped("source-run")
    assert repository.get_run_with_order("source-run") == before


def test_preparation_schema_matches_owned_record_and_rejects_fake_state(tmp_path):
    import json
    from pathlib import Path

    import jsonschema

    from dsnnml.service.s3_publication_intent import freeze_publication_intent

    schema = json.loads((Path(__file__).resolve().parents[2] / "contracts/s3-publication-preparation.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    repository, _, _, args, _ = required_source(tmp_path)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=freeze_publication_intent(**args), config=args["config"]):
        record = repository.get_run("source-run")["s3_publication_preparation"]
        validator.validate(record)
        for altered in (dict(record, outcome="normal"), dict(record, thread_id=True), dict(record, extra="forged")):
            with pytest.raises(jsonschema.ValidationError):
                validator.validate(altered)
    validator.validate(repository.get_run("source-run")["s3_publication_preparation"])
