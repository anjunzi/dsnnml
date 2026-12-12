"""Owned publication transactions on new synthetic control-plane databases."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy

import pytest

from dsnnml.service.order_repository import ProductionOrderRepository, ReadOnlyRunRepository
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from tests.service.test_s3_publication_intent import prepared


def running_source(tmp_path):
    source, args = prepared(tmp_path)
    repository = ProductionOrderRepository(tmp_path)
    order = {"order_id": "order-1"}
    initial = {"job_id": "source-run", "order_id": "order-1", "status": "pending"}
    repository.reserve(order=order, job_id="source-run", request_fingerprint="synthetic",
                       idempotency_key=None, initial_run=initial)
    repository.upsert_run(dict(initial, status="running"))
    args["order_checksum"] = "sha256:4e08302d9f0c3cc716f9bb1c8e4013a4dec28434aa701bf01b317831f70b19fd"
    intent = freeze_publication_intent(**args)
    expected = repository.get_run_with_order("source-run")
    return repository, expected, intent, args, source


def test_intent_is_committed_once_and_survives_repository_reconstruction(tmp_path):
    repository, expected, intent, args, source = running_source(tmp_path)
    registered, replayed = repository.register_publication_intent(
        expected=expected, intent=intent, config=args["config"],
    )
    assert replayed is False
    assert registered["status"] == "running"
    state = registered["s3_publication"]
    assert state == {"contract": "s3-run-publication-v1", "intent_json": intent.payload.decode("utf-8"),
                     "intent_checksum": intent.checksum, "receipts": {}, "phase": "prepared"}
    reopened = ProductionOrderRepository(tmp_path)
    observed = ReadOnlyRunRepository(reopened.db_path).get_run_with_order("source-run")
    assert observed == {"run": registered, "order": {"order_id": "order-1"}}
    again, replayed = reopened.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    assert replayed is True and again == registered
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_stale_failure_writer_preserves_independently_registered_intent(tmp_path):
    repository, expected, intent, args, source = running_source(tmp_path)
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    repository.upsert_run(dict(expected["run"], status="failed", error="synthetic publication interruption"))
    failed = repository.get_run("source-run")
    assert failed["status"] == "failed"
    assert failed["s3_publication"] == registered["s3_publication"]
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_canceling_keeps_intent_without_claiming_the_publisher_has_stopped(tmp_path):
    repository, expected, intent, args, _ = running_source(tmp_path)
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    repository.upsert_run(dict(registered, status="canceling"))
    current = repository.get_run("source-run")
    assert current["status"] == "canceling" and current["s3_publication"] == registered["s3_publication"]


def test_publication_failure_cannot_enter_ordinary_training_retry(tmp_path):
    repository, expected, intent, args, _ = running_source(tmp_path)
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    repository.upsert_run(dict(registered, status="failed"))
    source = repository.get_run_with_order("source-run")
    request = {"source_job_id": "source-run", "reason": "publication"}
    fingerprint = hashlib.sha256(json.dumps(request, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    initial = dict(job_id="new-retry", order_id="order-1", status="pending", source_job_id="source-run",
                   root_job_id="source-run", attempt=2, retry_reason="publication", retry_idempotency_key="",
                   retry_request_fingerprint=fingerprint)
    with pytest.raises(ValueError, match="publication"):
        repository.reserve_retry(source=source, initial_run=initial)
    assert repository.get_run("new-retry") is None
    assert repository.get_run_with_order("source-run") == source


@pytest.mark.parametrize("change", ["success", "reset_pending", "replace_intent", "replace_order", "replace_device"])
def test_general_status_writer_cannot_forge_or_rebind_publication(tmp_path, change):
    repository, expected, intent, args, _ = running_source(tmp_path)
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    proposed = deepcopy(registered)
    if change == "success":
        proposed["status"] = "succeeded"
    elif change == "reset_pending":
        proposed["status"] = "pending"
    elif change == "replace_intent":
        proposed["s3_publication"]["intent_checksum"] = "sha256:" + "b" * 64
    elif change == "replace_order":
        proposed["order_id"] = "other-order"
    else:
        proposed["device"] = "cuda"
    with pytest.raises(ValueError, match="publication"):
        repository.upsert_run(proposed)
    assert repository.get_run("source-run") == registered


@pytest.mark.parametrize("status", ["pending", "canceling", "failed", "canceled", "succeeded"])
def test_intent_registration_rejects_nonrunning_and_stale_observations(tmp_path, status):
    repository, expected, intent, args, _ = running_source(tmp_path)
    changed = dict(expected["run"], status=status)
    repository.upsert_run(changed)
    with pytest.raises(ValueError):
        repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    with pytest.raises(ValueError):
        repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                               intent=intent, config=args["config"])
    assert repository.get_run("source-run") == changed


@pytest.mark.parametrize("entry", ["reserve", "upsert"])
def test_publication_state_cannot_be_injected_at_general_repository_entries(tmp_path, entry):
    repository = ProductionOrderRepository(tmp_path)
    proposed = dict(job_id="forged-run", order_id="forged-order", status="pending", s3_publication={})
    with pytest.raises(ValueError, match="publication"):
        if entry == "reserve":
            repository.reserve(order={"order_id": "forged-order"}, job_id="forged-run",
                               request_fingerprint="synthetic", idempotency_key=None, initial_run=proposed)
        else:
            repository.upsert_run(proposed)
    assert repository.list_runs() == [] and repository.list() == []


def test_failure_during_intent_commit_keeps_original_run_and_source(tmp_path):
    repository, expected, intent, args, source = running_source(tmp_path)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("CREATE TRIGGER reject_publication BEFORE UPDATE ON training_runs "
                           "BEGIN SELECT RAISE(ABORT, 'synthetic publication commit failure'); END")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic publication"):
        repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    assert ReadOnlyRunRepository(repository.db_path).get_run_with_order("source-run") == expected
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_changed_source_cannot_be_registered_or_refrozen_over_existing_intent(tmp_path):
    repository, expected, intent, args, source = running_source(tmp_path)
    (source / "step.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError):
        repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    assert repository.get_run_with_order("source-run") == expected
    (source / "step.onnx").write_bytes(b"abc")
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    (source / "step.onnx").write_bytes(b"changed")
    replacement = freeze_publication_intent(**args)
    with pytest.raises(ValueError, match="immutable"):
        repository.register_publication_intent(expected=expected, intent=replacement, config=args["config"])
    assert repository.get_run("source-run") == registered
    assert (source / "step.onnx").read_bytes() == b"changed"


@pytest.mark.parametrize("status", ["canceling", "failed", "canceled"])
def test_generic_writer_cannot_reopen_a_stopped_or_canceling_publication(tmp_path, status):
    repository, expected, intent, args, _ = running_source(tmp_path)
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    repository.upsert_run(dict(registered, status=status))
    before = repository.get_run("source-run")
    with pytest.raises(ValueError, match="publication"):
        repository.upsert_run(registered)
    assert repository.get_run("source-run") == before


@pytest.mark.parametrize("competing", [False, True], ids=["same-intent", "different-intents"])
def test_concurrent_registration_never_replaces_the_winning_intent(tmp_path, competing):
    repository, expected, intent, args, source = running_source(tmp_path)
    other = intent
    if competing:
        (source / "other.onnx").write_bytes(b"def")
        other = freeze_publication_intent(**dict(args, files={"model": "other.onnx", "model_card": "card.json"}))

    def submit(selected):
        try:
            return repository.register_publication_intent(expected=expected, intent=selected, config=args["config"])
        except ValueError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(submit, selected) for selected in (intent, other)]
        results = [future.result(timeout=10) for future in futures]
    successes = [result for result in results if isinstance(result, tuple)]
    assert len(successes) == (1 if competing else 2)
    assert sum(replayed is False for _, replayed in successes) == 1
    winner = repository.get_run("source-run")
    assert all(result[0] == winner for result in successes)
    assert winner["s3_publication"]["intent_checksum"] in {intent.checksum, other.checksum}
