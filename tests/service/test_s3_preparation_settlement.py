"""Preparation failure closure via the existing owning settlement interface."""

import pytest

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from tests.service.test_s3_publication_preparation import required_source


def stopped_preparation(tmp_path, registered=False):
    repository, _, _, args, source = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with pytest.raises(RuntimeError, match="synthetic preparation failure"):
        with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                                intent=intent, config=args["config"]):
            if registered:
                repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                                       intent=intent, config=args["config"])
            raise RuntimeError("synthetic preparation failure")
    return repository, args["config"], source


@pytest.mark.parametrize("registered", [False, True])
def test_preparation_failure_closes_without_publisher_or_recovery_grant(tmp_path, registered):
    repository, _, source = stopped_preparation(tmp_path, registered)
    before = repository.get_run_with_order("source-run")
    closed, replayed = repository.settle_publication(expected=before, config=None, outcome="failed")
    assert not replayed and closed["status"] == "failed"
    settlement = closed["s3_publication_preparation_settlement"]
    assert settlement["contract"] == "s3-preparation-settlement-v1"
    assert settlement["stop_confirmed"] is True
    assert settlement["source_verified"] is False and settlement["recovery_authorized"] is False
    assert "s3_publication_execution" not in closed and "s3_publication_settlement" not in closed
    assert ("s3_publication" in closed) is registered
    for key in ("s3_publication_preparation", "s3_publication_handoff", "summary", "acceptance"):
        assert closed[key] == before["run"][key]
    again, replayed = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                   config=None, outcome="failed")
    assert replayed and again == closed
    with pytest.raises(OrderConflictError):
        repository.upsert_run(dict(closed, status="running"))
    assert (source / "step.onnx").read_bytes() == b"abc"


@pytest.mark.parametrize("outcome", ["succeeded", "pending", "running"])
def test_preparation_closure_cannot_report_success_or_reopen(tmp_path, outcome):
    repository, _, _ = stopped_preparation(tmp_path)
    before = repository.get_run_with_order("source-run")
    with pytest.raises(OrderConflictError):
        repository.settle_publication(expected=before, config=None, outcome=outcome)
    assert repository.get_run_with_order("source-run") == before


def test_active_preparer_failure_does_not_claim_stopped(tmp_path):
    repository, _, _, args, _ = required_source(tmp_path)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=freeze_publication_intent(**args), config=args["config"]):
        closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                 config=None, outcome="failed")
        assert closed["s3_publication_preparation_settlement"]["stop_confirmed"] is False
        assert closed["s3_publication_preparation"]["state"] == "active"
        assert closed["s3_publication_preparation_settlement"]["recovery_authorized"] is False
        with pytest.raises(OrderConflictError):
            repository.confirm_publication_preparation_stopped("source-run")
    # A genuine later owner return must remain visible without rewriting the
    # earlier negative closure into a positive stop or recovery assertion.
    current = repository.get_run_with_order("source-run")
    assert current["run"]["s3_publication_preparation"]["state"] == "returned"
    again, replayed = repository.settle_publication(expected=current, config=None, outcome="failed")
    assert replayed and again == current["run"]
    assert again["s3_publication_preparation_settlement"] == closed["s3_publication_preparation_settlement"]


@pytest.mark.parametrize("missing", ["s3_publication_preparation", "s3_publication_handoff"])
def test_missing_original_evidence_cannot_close_or_invent_stop(tmp_path, missing):
    from tests.service.test_s3_publication_handoff import corrupt_synthetic_run

    repository, _, _ = stopped_preparation(tmp_path)
    corrupt_synthetic_run(repository, (missing,))
    before = repository.get_run_with_order("source-run")
    with pytest.raises(OrderConflictError):
        repository.settle_publication(expected=before, config=None, outcome="failed")
    assert repository.get_run_with_order("source-run") == before


def test_unknown_os_stop_observation_closes_without_stop_grant(tmp_path, monkeypatch):
    # Fault injection at the OS-observation seam, not the repository methods.
    import os
    from pathlib import Path

    repository, _, _ = stopped_preparation(tmp_path)
    def unavailable(*args, **kwargs):
        raise OSError("synthetic OS lookup failure")
    if os.name == "nt":
        import winreg
        monkeypatch.setattr(winreg, "OpenKey", unavailable)
    else:
        read_text = Path.read_text
        def scoped_read(path, *args, **kwargs):
            if str(path) == "/proc/sys/kernel/random/boot_id":
                return unavailable()
            return read_text(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", scoped_read)
    closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                             config=None, outcome="failed")
    assert closed["s3_publication_preparation_settlement"]["stop_confirmed"] is False


@pytest.mark.parametrize("registered", [False, True])
def test_preparation_cancellation_stays_distinct_from_failure_and_success(tmp_path, registered):
    repository, _, source = stopped_preparation(tmp_path, registered)
    closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                             config=None, outcome="canceled")
    assert closed["status"] == "canceled"
    assert closed["s3_publication_preparation_settlement"]["outcome"] == "canceled"
    with pytest.raises(OrderConflictError):
        repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=None, outcome="failed")
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_failed_closure_commit_preserves_unsettled_source(tmp_path):
    import sqlite3
    from contextlib import closing

    repository, _, _ = stopped_preparation(tmp_path)
    before = repository.get_run_with_order("source-run")
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_preparation_closure BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication_preparation_settlement') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic closure commit failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic closure commit"):
        repository.settle_publication(expected=before, config=None, outcome="failed")
    assert repository.get_run_with_order("source-run") == before


@pytest.mark.parametrize("key,value", [("stop_confirmed", True), ("source_verified", True),
                                     ("recovery_authorized", True), ("preparation_checksum", "sha256:" + "0" * 64)])
def test_generic_status_cannot_inject_or_replace_preparation_settlement(tmp_path, key, value):
    from copy import deepcopy

    repository, _, _ = stopped_preparation(tmp_path)
    before = repository.get_run("source-run")
    with pytest.raises(OrderConflictError):
        repository.upsert_run({**before, "s3_publication_preparation_settlement": {key: value}})
    closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                             config=None, outcome="failed")
    altered = deepcopy(closed)
    altered["s3_publication_preparation_settlement"][key] = False if key == "stop_confirmed" else value
    with pytest.raises(OrderConflictError):
        repository.upsert_run(altered)
    assert repository.get_run("source-run") == closed


def _exit_preparation(root, config, payload, registered):
    import os

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_publication_intent import S3PublicationIntent

    repository = ProductionOrderRepository(root)
    intent = S3PublicationIntent(payload)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"), intent=intent, config=config):
        if registered:
            repository.register_publication_intent(expected=repository.get_run_with_order("source-run"), intent=intent, config=config)
        os._exit(75)


@pytest.mark.parametrize("registered", [False, True])
def test_actual_preparer_exit_is_observed_before_failure_closure(tmp_path, registered):
    import multiprocessing

    repository, _, _, args, source = required_source(tmp_path)
    process = multiprocessing.get_context("spawn").Process(target=_exit_preparation,
        args=(tmp_path, args["config"], freeze_publication_intent(**args).payload, registered))
    process.start()
    try:
        process.join(timeout=20)
        assert process.exitcode == 75
        closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                                 config=None, outcome="failed")
        assert closed["s3_publication_preparation"]["state"] == "stopped"
        assert closed["s3_publication_preparation"]["outcome"] == "process_exit"
        assert closed["s3_publication_preparation_settlement"]["stop_confirmed"] is True
        assert closed["s3_publication_preparation_settlement"]["recovery_authorized"] is False
        assert "s3_publication_execution" not in closed
        assert (source / "step.onnx").read_bytes() == b"abc"
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive(), "owned preparation closure test process did not stop"
        process.close()


def test_preparation_settlement_schema_matches_owned_closure(tmp_path):
    import json
    from pathlib import Path

    import jsonschema

    schema = json.loads((Path(__file__).resolve().parents[2] / "contracts/s3-preparation-settlement.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    repository, _, _ = stopped_preparation(tmp_path)
    closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"),
                                             config=None, outcome="failed")
    value = closed["s3_publication_preparation_settlement"]
    validator.validate(value)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(dict(value, recovery_authorized=True))
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(dict(value, outcome="succeeded"))
