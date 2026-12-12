"""Trusted publication invocation bookkeeping; no training or network calls."""

import json
import multiprocessing
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from pathlib import Path

import pytest
from botocore.stub import Stubber

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from tests.service.test_s3_publication_receipts import add_read, receipt_case
from tests.service.test_s3_publication_repository import running_source


def publication_case(tmp_path):
    repository, expected, intent, args, source = running_source(tmp_path)
    repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    return repository, repository.get_run_with_order("source-run"), args["config"], source


def test_live_invocation_is_not_stopped_and_return_is_not_run_success(tmp_path):
    repository, expected, config, source = publication_case(tmp_path)
    with repository.publication_execution(expected=expected, config=config):
        current = repository.get_run("source-run")
        assert current["s3_publication_execution"]["state"] == "active"
        with pytest.raises(ValueError, match="not stopped"):
            repository.confirm_publication_stopped("source-run")
    proof = repository.confirm_publication_stopped("source-run")
    assert proof["method"] == "owner_return"
    assert proof["scope"] == "recorded_publisher_process_only"
    assert proof["recovery_authorized"] is False
    completed = repository.get_run("source-run")
    assert completed["status"] == "running"
    assert completed["s3_publication_execution"]["state"] == "returned"
    assert completed["s3_publication_execution"]["outcome"] == "normal"
    assert completed["s3_publication"] == expected["run"]["s3_publication"]
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_generic_writers_cannot_inject_publication_execution(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    with pytest.raises(ValueError, match="publication"):
        repository.upsert_run(dict(job_id="forged", status="failed", s3_publication_execution={"state": "returned"}))
    assert repository.list_runs() == []


def test_stale_failure_snapshot_keeps_owned_return_fact(tmp_path):
    repository, expected, config, _ = publication_case(tmp_path)
    with repository.publication_execution(expected=expected, config=config):
        active = repository.get_run("source-run")
    returned = repository.get_run("source-run")
    repository.upsert_run(dict(active, status="failed", error="synthetic later failure"))
    assert repository.get_run("source-run")["s3_publication_execution"] == returned["s3_publication_execution"]
    assert repository.confirm_publication_stopped("source-run")["method"] == "owner_return"


def test_ordinary_writer_cannot_claim_live_publication_has_returned(tmp_path):
    repository, expected, config, _ = publication_case(tmp_path)
    with repository.publication_execution(expected=expected, config=config):
        active = repository.get_run("source-run")
        forged = deepcopy(active)
        forged["s3_publication_execution"].update(state="returned", outcome="normal")
        with pytest.raises(ValueError, match="publication"):
            repository.upsert_run(forged)
        assert repository.get_run("source-run") == active


def test_owned_receipt_registration_requires_current_invocation_token(tmp_path):
    repository, expected, config, _, sdk, key, uri = receipt_case(tmp_path)
    with Stubber(sdk) as stub, S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with repository.publication_execution(expected=expected, config=config) as token:
            current = repository.get_run_with_order("source-run")
            with pytest.raises(ValueError, match="publication"):
                repository.record_publication_object(expected=current, config=config, store=store, role="model", uri=uri)
            add_read(stub, key)
            repository.record_publication_object(expected=current, config=config, store=store, role="model", uri=uri, execution=token)
        after = repository.get_run_with_order("source-run")
        with pytest.raises(ValueError, match="publication"):
            repository.record_publication_object(expected=after, config=config, store=store, role="model", uri=uri, execution=token)
        stub.assert_no_pending_responses()


def _exit_during_invocation(jobs_dir, config_path, config_sha256, pipe):
    from dsnnml.service.s3_publication_config import load_publication_config

    repository = ProductionOrderRepository(jobs_dir)
    config = load_publication_config(config_path, sha256=config_sha256)
    expected = repository.get_run_with_order("source-run")
    with repository.publication_execution(expected=expected, config=config):
        pipe.send("registered")
        if not pipe.poll(15) or pipe.recv() != "exit":
            raise RuntimeError("synthetic publisher gate expired")
        os._exit(73)  # This owned test process exits without running context cleanup.


def test_real_process_exit_is_observed_and_persisted_without_old_run_backfill(tmp_path):
    repository, expected, config, source = publication_case(tmp_path)
    context = multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    config_path = Path(__file__).resolve().parents[2] / "contracts/examples/s3-publication-service.json"
    process = context.Process(target=_exit_during_invocation,
                              args=(str(tmp_path), str(config_path), config.sha256, child))
    try:
        process.start()
        child.close()
        assert parent.poll(15), "owned synthetic publisher did not register in time"
        assert parent.recv() == "registered"
        active = repository.get_run("source-run")
        assert active["s3_publication_execution"]["owner"]["identity"]["pid"] == process.pid
        with pytest.raises(ValueError, match="not stopped"):
            repository.confirm_publication_stopped("source-run")
        parent.send("exit")
        process.join(timeout=10)
        assert process.exitcode == 73
        assert repository.get_run("source-run")["s3_publication_execution"]["state"] == "active"
        proof = repository.confirm_publication_stopped("source-run")
        assert proof["method"] == "process_exit" and proof["recovery_authorized"] is False
        assert repository.get_run("source-run")["s3_publication_execution"]["state"] == "stopped"
        assert ProductionOrderRepository(tmp_path).confirm_publication_stopped("source-run") == proof
        repository.upsert_run(dict(active, status="failed"))
        assert repository.confirm_publication_stopped("source-run") == proof
        assert repository.get_run("source-run")["s3_publication"] == expected["run"]["s3_publication"]
        assert (source / "step.onnx").read_bytes() == b"abc"
    finally:
        if process.pid is not None and process.is_alive():
            process.terminate()
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
        assert process.pid is None or not process.is_alive(), "owned test process failed to stop"
        parent.close()
        child.close()
        if process.pid is not None:
            process.close()


def test_absent_publisher_journal_never_gets_retroactive_stop_evidence(tmp_path):
    repository, expected, _, _ = publication_case(tmp_path)
    repository.upsert_run(dict(expected["run"], status="failed"))
    before = repository.get_run_with_order("source-run")
    with pytest.raises(ValueError, match="no historical backfill"):
        repository.confirm_publication_stopped("source-run")
    assert repository.get_run_with_order("source-run") == before


def test_body_exception_records_return_without_reporting_success(tmp_path):
    repository, expected, config, source = publication_case(tmp_path)
    with pytest.raises(RuntimeError, match="synthetic publication failed"):
        with repository.publication_execution(expected=expected, config=config):
            (source / "step.onnx").write_bytes(b"changed")
            raise RuntimeError("synthetic publication failed")
    assert repository.get_run("source-run")["s3_publication_execution"]["outcome"] == "exception"
    assert repository.confirm_publication_stopped("source-run")["recovery_authorized"] is False
    assert repository.get_run("source-run")["status"] == "running"
    assert (source / "step.onnx").read_bytes() == b"changed"


def test_return_transaction_failure_is_not_guessed_to_mean_stopped(tmp_path):
    repository, expected, config, _ = publication_case(tmp_path)
    with pytest.raises(sqlite3.IntegrityError, match="synthetic stop failure"):
        with repository.publication_execution(expected=expected, config=config):
            with closing(sqlite3.connect(repository.db_path)) as connection, connection:
                connection.execute("CREATE TRIGGER reject_return BEFORE UPDATE ON training_runs "
                                   "BEGIN SELECT RAISE(ABORT, 'synthetic stop failure'); END")
    assert repository.get_run("source-run")["s3_publication_execution"]["state"] == "active"
    with pytest.raises(ValueError, match="not stopped"):
        repository.confirm_publication_stopped("source-run")


def test_different_thread_cannot_use_the_invocation_token(tmp_path):
    repository, expected, config, _, sdk, _, uri = receipt_case(tmp_path)
    with Stubber(sdk), S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with repository.publication_execution(expected=expected, config=config) as token:
            observed = repository.get_run_with_order("source-run")
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(repository.record_publication_object, expected=observed, config=config,
                                     store=store, role="model", uri=uri, execution=token)
                with pytest.raises(ValueError, match="another owner"):
                    future.result(timeout=5)


@pytest.mark.parametrize("fault", ["nonce", "owner", "scope", "thread", "mode"])
def test_generic_writer_cannot_rebind_active_invocation(tmp_path, fault):
    repository, expected, config, _ = publication_case(tmp_path)
    with repository.publication_execution(expected=expected, config=config):
        active = repository.get_run("source-run")
        modified = deepcopy(active)
        journal = modified["s3_publication_execution"]
        if fault == "nonce":
            journal["nonce"] = "0" * 32
        elif fault == "owner":
            journal["owner"]["identity"]["pid"] = 1
        elif fault == "scope":
            journal["scope"] = "all_children_stopped"
        elif fault == "thread":
            journal["thread_id"] += 1
        else:
            modified["execution_mode"] = "other"
        with pytest.raises(ValueError, match="publication"):
            repository.upsert_run(modified)
        assert repository.get_run("source-run") == active


def test_concurrent_attempts_register_one_invocation_and_never_reopen_it(tmp_path):
    repository, expected, config, _ = publication_case(tmp_path)

    def invoke():
        try:
            with repository.publication_execution(expected=expected, config=config):
                pass
            return "returned"
        except ValueError:
            return "refused"

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(invoke) for _ in range(2)]
        results = [future.result(timeout=10) for future in futures]
    assert sorted(results) == ["refused", "returned"]
    with pytest.raises(ValueError):
        with repository.publication_execution(expected=repository.get_run_with_order("source-run"), config=config):
            raise AssertionError("cannot reopen the same invocation")


def test_unavailable_os_observation_cannot_confirm_even_a_returned_invocation(tmp_path, monkeypatch):
    repository, expected, config, _ = publication_case(tmp_path)
    with repository.publication_execution(expected=expected, config=config):
        pass
    before = repository.get_run_with_order("source-run")
    with monkeypatch.context() as patch:
        if os.name == "nt":
            import ctypes

            def denied_library(*args, **kwargs):
                raise PermissionError("synthetic OS access denied")

            patch.setattr(ctypes, "WinDLL", denied_library)
        else:
            import io

            original = io.open
            target = "/proc/" + str(os.getpid()) + "/stat"

            def denied_stat(path, *args, **kwargs):
                if str(path) == target:
                    raise PermissionError("synthetic OS access denied")
                return original(path, *args, **kwargs)

            patch.setattr(io, "open", denied_stat)
        with pytest.raises(ValueError, match="unknown"):
            repository.confirm_publication_stopped("source-run")
    assert repository.get_run_with_order("source-run") == before


def test_publication_execution_schema_describes_limited_internal_authority(tmp_path):
    import jsonschema

    repository, expected, config, _ = publication_case(tmp_path)
    path = Path(__file__).resolve().parents[2] / "contracts/s3-publication-execution.schema.json"
    schema = json.loads(path.read_text("utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    with repository.publication_execution(expected=expected, config=config):
        active = repository.get_run("source-run")["s3_publication_execution"]
        validator.validate(active)
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(dict(active, outcome="normal"))
    returned = repository.get_run("source-run")["s3_publication_execution"]
    validator.validate(returned)
    for key, value in (("scope", "whole_run"), ("thread_id", True), ("approved", True)):
        with pytest.raises(jsonschema.ValidationError):
            validator.validate(dict(returned, **{key: value}))


@pytest.mark.parametrize("field", ["attempt", "delivery_options"])
def test_publication_identity_never_confuses_boolean_and_numeric_values(tmp_path, field):
    repository, expected, intent, args, _ = running_source(tmp_path)
    repository.upsert_run(dict(expected["run"], attempt=1, delivery_options={"onnx_simplify": False}))
    expected = repository.get_run_with_order("source-run")
    registered, _ = repository.register_publication_intent(expected=expected, intent=intent, config=args["config"])
    modified = deepcopy(registered)
    modified[field] = True if field == "attempt" else {"onnx_simplify": 0}
    with pytest.raises(ValueError, match="identity"):
        repository.upsert_run(modified)
    assert repository.get_run("source-run") == registered
