"""Durable prepare/register/publish transitions via existing repository methods."""

import json
import sqlite3
from contextlib import closing
from copy import deepcopy

import pytest

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from tests.service.test_s3_publication_preparation import required_source


def ready_source(tmp_path):
    repository, _, _, args, _ = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=intent, config=args["config"]):
        repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                               intent=intent, config=args["config"])
    return repository, args["config"]


def test_preparation_registers_handoff_before_intent_then_publisher_consumes_once(tmp_path):
    repository, _, _, args, _ = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=intent, config=args["config"]):
        before = repository.get_run_with_order("source-run")
        gate = before["run"]["s3_publication_handoff"]
        assert gate["phase"] == "preparing" and gate["execution_binding"] is None
        assert "s3_publication" not in before["run"]
        repository.register_publication_intent(expected=before, intent=intent, config=args["config"])
        ready = repository.get_run("source-run")["s3_publication_handoff"]
        assert ready["phase"] == "ready" and ready["execution_binding"] is None
    with repository.publication_execution(expected=repository.get_run_with_order("source-run"), config=args["config"]):
        active = repository.get_run("source-run")
        gate = active["s3_publication_handoff"]
        assert gate["phase"] == "started"
        assert gate["execution_binding"] == active["s3_publication_execution"]["binding"]
        assert active["s3_publication_preparation"]["state"] == "returned"
    finished = repository.get_run("source-run")
    assert finished["s3_publication_handoff"] == gate
    assert finished["s3_publication_execution"]["state"] == "returned"


def corrupt_synthetic_run(repository, remove):
    """Inject a storage corruption into this test's new DB, not an API action."""
    run = repository.get_run("source-run")
    for field in remove:
        run.pop(field, None)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), "source-run"))


@pytest.mark.parametrize("remove", [
    ("s3_publication_execution",), ("s3_publication_handoff",),
    ("s3_publication_handoff", "s3_publication_preparation"),
])
def test_consumed_handoff_cannot_disguise_missing_execution_or_preparation(tmp_path, remove):
    repository, config = ready_source(tmp_path)
    with repository.publication_execution(expected=repository.get_run_with_order("source-run"), config=config):
        pass
    corrupt_synthetic_run(repository, remove)
    source = repository.get_run_with_order("source-run")
    with pytest.raises(OrderConflictError):
        repository.confirm_publication_stopped("source-run")
    with pytest.raises(OrderConflictError):
        with repository.publication_execution(expected=source, config=config):
            raise AssertionError("corrupted handoff dispatched")
    assert repository.get_run_with_order("source-run") == source


def test_publisher_cannot_start_while_preparer_is_active(tmp_path):
    repository, _, _, args, _ = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=intent, config=args["config"]):
        repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                               intent=intent, config=args["config"])
        before = repository.get_run_with_order("source-run")
        with pytest.raises(OrderConflictError):
            with repository.publication_execution(expected=before, config=args["config"]):
                raise AssertionError("active preparation was bypassed")
        assert repository.get_run_with_order("source-run") == before


def test_publisher_commit_failure_leaves_gate_unused_and_no_execution(tmp_path):
    repository, config = ready_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_owned_start BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication_execution') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic start commit failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic start commit"):
        with repository.publication_execution(expected=before, config=config):
            raise AssertionError("uncommitted publisher ran")
    assert repository.get_run_with_order("source-run") == before
    assert before["run"]["s3_publication_handoff"]["phase"] == "ready"


def test_stale_status_cannot_reset_consumed_handoff(tmp_path):
    repository, config = ready_source(tmp_path)
    stale = repository.get_run("source-run")
    with repository.publication_execution(expected=repository.get_run_with_order("source-run"), config=config):
        pass
    before = repository.get_run("source-run")
    repository.upsert_run(dict(stale, status="failed"))
    observed = repository.get_run("source-run")
    assert observed["s3_publication_handoff"] == before["s3_publication_handoff"]
    assert observed["s3_publication_execution"] == before["s3_publication_execution"]
    forged = deepcopy(observed)
    forged["s3_publication_handoff"]["execution_binding"] = "0" * 64
    with pytest.raises(OrderConflictError):
        repository.upsert_run(forged)


def test_new_prepared_source_cannot_downgrade_to_legacy_unowned_start(tmp_path):
    repository, config = ready_source(tmp_path)
    corrupt_synthetic_run(repository, ("s3_publication_handoff", "s3_publication_preparation"))
    before = repository.get_run_with_order("source-run")
    with pytest.raises(OrderConflictError):
        with repository.publication_execution(expected=before, config=config):
            raise AssertionError("new prepared source silently became a legacy publisher")
    assert repository.get_run_with_order("source-run") == before


def test_intent_commit_failure_keeps_preparing_gate_and_real_exception_return(tmp_path):
    repository, _, _, args, _ = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_owned_intent BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication') IS NOT NULL
            BEGIN SELECT RAISE(ABORT, 'synthetic intent commit failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic intent commit"):
        with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                                intent=intent, config=args["config"]):
            repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                                   intent=intent, config=args["config"])
    current = repository.get_run("source-run")
    assert current["s3_publication_handoff"]["phase"] == "preparing"
    assert current["s3_publication_preparation"]["state"] == "returned"
    assert current["s3_publication_preparation"]["outcome"] == "exception"
    assert "s3_publication" not in current and "s3_publication_execution" not in current
    assert repository.confirm_publication_preparation_stopped("source-run")["recovery_authorized"] is False


@pytest.mark.parametrize("phase", ["ready", "started"])
def test_status_writer_cannot_advance_unconsumed_handoff(tmp_path, phase):
    repository, _, _, args, _ = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=intent, config=args["config"]):
        current = repository.get_run("source-run")
        changed = deepcopy(current)
        changed["s3_publication_handoff"]["phase"] = phase
        with pytest.raises(OrderConflictError):
            repository.upsert_run(changed)
        assert repository.get_run("source-run") == current


def test_same_intent_registration_replays_its_committed_handoff(tmp_path):
    repository, _, _, args, _ = required_source(tmp_path)
    intent = freeze_publication_intent(**args)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            intent=intent, config=args["config"]):
        before = repository.get_run_with_order("source-run")
        registered, replayed = repository.register_publication_intent(expected=before, intent=intent, config=args["config"])
        assert not replayed
        again, replayed = repository.register_publication_intent(expected=before, intent=intent, config=args["config"])
        assert replayed and again == registered
        assert again["s3_publication_handoff"]["phase"] == "ready"


def _exit_after_intent(root, config, payload):
    import os

    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_publication_intent import S3PublicationIntent

    repository = ProductionOrderRepository(root)
    intent = S3PublicationIntent(payload)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"), intent=intent, config=config):
        repository.register_publication_intent(expected=repository.get_run_with_order("source-run"), intent=intent, config=config)
        os._exit(74)


def test_actual_exit_after_intent_retains_ready_gate_without_publisher_proof(tmp_path):
    import multiprocessing

    repository, _, _, args, _ = required_source(tmp_path)
    process = multiprocessing.get_context("spawn").Process(target=_exit_after_intent,
        args=(tmp_path, args["config"], freeze_publication_intent(**args).payload))
    process.start()
    try:
        process.join(timeout=20)
        assert process.exitcode == 74
        current = repository.get_run("source-run")
        assert current["s3_publication_handoff"]["phase"] == "ready"
        assert "s3_publication_execution" not in current
        assert repository.confirm_publication_preparation_stopped("source-run")["method"] == "process_exit"
        with pytest.raises(OrderConflictError):
            repository.confirm_publication_stopped("source-run")
        before = repository.get_run_with_order("source-run")
        with pytest.raises(OrderConflictError):
            with repository.publication_execution(expected=before, config=args["config"]):
                raise AssertionError("stopped preparer became a new publisher without recovery registration")
        assert repository.get_run_with_order("source-run") == before
    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive(), "owned handoff test process did not stop"
        process.close()


def test_handoff_schema_matches_ready_started_records(tmp_path):
    from pathlib import Path

    import jsonschema

    schema = json.loads((Path(__file__).resolve().parents[2] / "contracts/s3-publication-handoff.schema.json").read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    repository, config = ready_source(tmp_path)
    gate = repository.get_run("source-run")["s3_publication_handoff"]
    validator.validate(gate)
    with pytest.raises(jsonschema.ValidationError):
        validator.validate(dict(gate, phase="started"))
    with repository.publication_execution(expected=repository.get_run_with_order("source-run"), config=config):
        validator.validate(repository.get_run("source-run")["s3_publication_handoff"])


@pytest.mark.parametrize("phase", [{}, [], True, None])
def test_malformed_handoff_phase_is_a_controlled_refusal(tmp_path, phase):
    repository, config = ready_source(tmp_path)
    run = repository.get_run("source-run")
    run["s3_publication_handoff"]["phase"] = phase
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), "source-run"))
    before = repository.get_run_with_order("source-run")
    with pytest.raises(OrderConflictError):
        with repository.publication_execution(expected=before, config=config):
            raise AssertionError("malformed handoff dispatched")
    assert repository.get_run_with_order("source-run") == before
