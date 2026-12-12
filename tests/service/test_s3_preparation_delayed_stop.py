"""Later actual owner exit must not rewrite an earlier negative closure."""

import json
import multiprocessing
from copy import deepcopy

import pytest

from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_intent import S3PublicationIntent, freeze_publication_intent
from dsnnml.service.s3_publication_upload import publish
from tests.service.test_s3_publication_repository import running_source
from tests.service.test_s3_publication_service_cpu import MemoryS3


def _close_while_active(root, config, payload, ready, release):
    import os

    repository = ProductionOrderRepository(root)
    with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                            config=config, intent=S3PublicationIntent(payload)):
        repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=None, outcome="failed")
        ready.set()
        if not release.wait(timeout=20):
            os._exit(77)
        os._exit(76)


def test_later_actual_exit_requalifies_source_without_rewriting_negative_closure(tmp_path):
    repository, expected, _, args, source = running_source(tmp_path)
    acceptance = dict(schema_version="2.0", criteria_version="v2", status="not_requested", publishable=False,
        required_count=0, passed_count=0, criteria=[], optional_warning_count=0, optional_warning_criteria=[], error=None)
    (source / "card.json").write_text(json.dumps(dict(acceptance=acceptance)), encoding="utf-8")
    repository.upsert_run(dict(expected["run"], summary=dict(acceptance=acceptance, acceptance_status="not_requested"),
        acceptance=acceptance, acceptance_status="not_requested",
        s3_publication_required=dict(contract="s3-service-prepared-publication-v1", config_sha256=args["config"].sha256)))
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    process = context.Process(target=_close_while_active,
        args=(tmp_path, args["config"], freeze_publication_intent(**args).payload, ready, release))
    process.start()
    try:
        assert ready.wait(timeout=15)
        before = repository.get_run_with_order("source-run")
        negative = before["run"]["s3_publication_preparation_settlement"]
        assert negative["stop_confirmed"] is False
        sdk = MemoryS3()
        sdk.fail_card_once = False
        with S3RemoteArtifactStore(args["config"].profile, client=sdk) as store:
            with pytest.raises(OrderConflictError, match="not stopped"):
                repository.reserve_publication_retry(source=before, job_id="still-live", config=args["config"], store=store)
            assert repository.get_run("still-live") is None and repository.get_run_with_order("source-run") == before
            release.set()
            process.join(timeout=10)
            assert process.exitcode == 76
            pending, _ = repository.reserve_publication_retry(source=before, job_id="later-stop", config=args["config"], store=store)
            current = repository.get_run_with_order("source-run")
            assert current["run"]["s3_publication_preparation"]["outcome"] == "process_exit"
            assert current["run"]["s3_publication_preparation_settlement"] == negative
            left, right = deepcopy(before), deepcopy(current)
            left["run"].pop("s3_publication_preparation")
            right["run"].pop("s3_publication_preparation")
            assert left == right
            publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=args["config"], store=store)
            result, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                config=args["config"], store=store, outcome="succeeded")
            assert result["status"] == "succeeded" and len(sdk.objects) == 3
            assert repository.get_run_with_order("source-run") == current
    finally:
        release.set()
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        assert not process.is_alive(), "owned delayed preparation test process did not stop"
        process.close()


def test_failed_return_receipt_commit_does_not_invent_a_stopped_preparer(tmp_path):
    import sqlite3
    from contextlib import closing

    from tests.service.test_s3_publication_preparation import required_source

    repository, _, _, args, source = required_source(tmp_path)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("""CREATE TRIGGER fail_prepare_return BEFORE UPDATE ON training_runs
            WHEN json_extract(NEW.status_json, '$.s3_publication_preparation.state') = 'returned'
            BEGIN SELECT RAISE(ABORT, 'synthetic return receipt commit failure'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="synthetic return receipt"):
        with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                                intent=freeze_publication_intent(**args), config=args["config"]):
            pass
    closed, _ = repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=None, outcome="failed")
    assert closed["s3_publication_preparation"]["state"] == "active"
    assert closed["s3_publication_preparation_settlement"]["stop_confirmed"] is False
    sdk = MemoryS3()
    with S3RemoteArtifactStore(args["config"].profile, client=sdk) as store:
        with pytest.raises(OrderConflictError, match="not stopped"):
            repository.reserve_publication_retry(source=repository.get_run_with_order("source-run"),
                job_id="unproven-return", config=args["config"], store=store)
    assert repository.get_run("unproven-return") is None and repository.get_run("source-run") == closed
    assert "s3_publication_execution" not in closed
    assert (source / "step.onnx").read_bytes() == b"abc" and not sdk.puts
