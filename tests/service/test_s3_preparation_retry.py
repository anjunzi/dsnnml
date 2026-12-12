"""Reuse prepared originals through the existing publication retry interface."""

import json
from unittest.mock import patch

import pytest

from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
from dsnnml.service.s3_publication_intent import freeze_publication_intent
from dsnnml.service.s3_publication_upload import publish
from tests.service.test_s3_publication_repository import running_source
from tests.service.test_s3_publication_service_cpu import MemoryS3


def failed_prepared_source(tmp_path, *, registered=False, owner_exit=False):
    repository, expected, _, args, source = running_source(tmp_path)
    acceptance = dict(schema_version="2.0", criteria_version="v2", status="not_requested", publishable=False,
        required_count=0, passed_count=0, criteria=[], optional_warning_count=0,
        optional_warning_criteria=[], error=None)
    (source / "card.json").write_text(json.dumps(dict(acceptance=acceptance)), encoding="utf-8")
    repository.upsert_run(dict(expected["run"], summary=dict(loss=.1, acceptance=acceptance, acceptance_status="not_requested"),
        acceptance=acceptance, acceptance_status="not_requested", delivery_options={"opset": 14},
        submitted_at="2026-11-27T12:00:00+08:00",
        s3_publication_required=dict(contract="s3-service-prepared-publication-v1", config_sha256=args["config"].sha256)))
    intent = freeze_publication_intent(**args)
    if owner_exit:
        import multiprocessing

        from tests.service.test_s3_preparation_settlement import _exit_preparation

        process = multiprocessing.get_context("spawn").Process(target=_exit_preparation,
            args=(tmp_path, args["config"], intent.payload, registered))
        process.start()
        try:
            process.join(timeout=20)
            assert process.exitcode == 75
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
            assert not process.is_alive(), "owned preparation retry test process did not stop"
            process.close()
    else:
        with pytest.raises(RuntimeError, match="synthetic prepare failure"):
            with repository.publication_preparation(expected=repository.get_run_with_order("source-run"),
                                                    intent=intent, config=args["config"]):
                if registered:
                    repository.register_publication_intent(expected=repository.get_run_with_order("source-run"),
                                                           intent=intent, config=args["config"])
                raise RuntimeError("synthetic prepare failure")
    repository.settle_publication(expected=repository.get_run_with_order("source-run"), config=None, outcome="failed")
    return repository, args["config"], source


@pytest.mark.parametrize("registered", [False, True])
def test_new_run_registers_fixed_preparation_without_changing_failed_source(tmp_path, registered):
    repository, config, source = failed_prepared_source(tmp_path, registered=registered)
    before = repository.get_run_with_order("source-run")
    original = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    sdk = MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        pending, replayed = repository.reserve_publication_retry(source=before, job_id="prepare-retry-1",
                                                                 config=config, store=store)
    assert not replayed and pending["status"] == "pending"
    assert pending["attempt"] == 2 and pending["source_job_id"] == "source-run"
    assert pending["s3_publication"]["intent_json"] == before["run"]["s3_publication_preparation"]["intent_json"]
    assert pending["s3_publication"]["receipts"] == {}
    assert pending["summary"] == before["run"]["summary"]
    assert pending["delivery_options"] == before["run"]["delivery_options"]
    assert pending["s3_publication_retry"]["origin_run_id"] == "source-run"
    assert [a["run_id"] for a in pending["s3_publication_retry"]["ancestors"]] == ["source-run"]
    assert not {"s3_publication_preparation", "s3_publication_preparation_settlement",
                "s3_publication_execution", "s3_publication_settlement"}.intersection(pending)
    assert repository.get_run_with_order("source-run") == before
    assert {name: (source / name).read_bytes() for name in original} == original
    assert not sdk.puts and not (tmp_path / pending["job_id"]).exists()


def corrupt_test_run(repository, change):
    """Fault injection into this test's own SQLite file; assert via repository."""
    import sqlite3
    from contextlib import closing

    run = repository.get_run("source-run")
    change(run)
    with closing(sqlite3.connect(repository.db_path)) as connection, connection:
        connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), "source-run"))


@pytest.mark.parametrize("fault", ["missing-preparation", "missing-gate", "missing-closure", "model", "card",
                                   "results", "started", "closure-grant", "scope", "budget"])
def test_bad_preparation_source_is_refused_before_new_run_or_upload(tmp_path, fault):
    from dataclasses import replace

    repository, config, source = failed_prepared_source(tmp_path)
    remove = {"missing-preparation": "s3_publication_preparation", "missing-gate": "s3_publication_handoff",
              "missing-closure": "s3_publication_preparation_settlement"}
    if fault in remove:
        corrupt_test_run(repository, lambda run: run.pop(remove[fault]))
    elif fault in {"model", "card"}:
        (source / ("step.onnx" if fault == "model" else "card.json")).write_bytes(b"corrupt")
    elif fault == "results":
        corrupt_test_run(repository, lambda run: run["summary"].update(loss=999))
    elif fault == "started":
        corrupt_test_run(repository, lambda run: run["s3_publication_handoff"].update(phase="started"))
    elif fault == "closure-grant":
        corrupt_test_run(repository, lambda run: run["s3_publication_preparation_settlement"].update(recovery_authorized=True))
    elif fault == "budget":
        config = replace(config, profile=replace(config.profile, max_publication_bytes=config.profile.max_publication_bytes - 1))
    else:
        config = replace(config, sha256="f" * 64)
    before = repository.get_run_with_order("source-run")
    sdk = MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(ValueError):
            repository.reserve_publication_retry(source=before, job_id="must-not-exist", config=config, store=store)
    assert repository.get_run("must-not-exist") is None
    assert repository.get_run_with_order("source-run") == before
    assert not sdk.puts


@pytest.mark.parametrize("fault", ["model", "ancestor", "canceled", "output-denied"])
def test_queued_preparation_retry_rechecks_before_upload(tmp_path, fault):
    from dsnnml.service.order_repository import OrderConflictError

    class DeniedS3(MemoryS3):
        def put_object(self, **request):
            raise PermissionError("synthetic output authorization revoked")

    repository, config, source = failed_prepared_source(tmp_path)
    sdk = DeniedS3() if fault == "output-denied" else MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        pending, _ = repository.reserve_publication_retry(source=repository.get_run_with_order("source-run"),
            job_id="queued-prepare", config=config, store=store)
        if fault == "model":
            (source / "step.onnx").write_bytes(b"tampered-after-admission")
        elif fault == "ancestor":
            corrupt_test_run(repository, lambda run: run.update(error="changed ancestor after admission"))
        elif fault == "canceled":
            repository.upsert_run(dict(pending, cancel_requested=True))
        before = repository.get_run_with_order("source-run")
        diagnostics = {
            "model": "recheck failed",
            "ancestor": "ancestor identity changed",
            "canceled": "unused pending gate",
            "output-denied": "S3 conditional publication failed",
        }
        with patch.object(sdk, "put_object", wraps=sdk.put_object) as attempts:
            with pytest.raises((ValueError, RuntimeError, OSError), match=diagnostics[fault]):
                publish(repository, expected=repository.get_run_with_order("queued-prepare"), config=config, store=store)
            assert attempts.call_count == (1 if fault == "output-denied" else 0)
            if fault == "output-denied":
                assert attempts.call_args.kwargs["Key"].endswith("/objects/model.onnx")
                assert attempts.call_args.kwargs["IfNoneMatch"] == "*"
        result = repository.get_run("queued-prepare")
        if fault != "output-denied":
            assert "s3_publication_execution" not in result
            assert result["s3_publication_retry"]["phase"] == "pending"
        else:
            assert result["s3_publication_execution"]["outcome"] == "exception"
        assert repository.get_run_with_order("source-run") == before
        assert not sdk.puts and not sdk.objects
        with pytest.raises(OrderConflictError):
            repository.upsert_run(dict(result, status="succeeded"))
    assert not sdk.puts and not (tmp_path / pending["job_id"]).exists()


@pytest.mark.parametrize("registered", [False, True])
def test_prepared_retry_publishes_original_model_card_and_results(tmp_path, registered):
    repository, config, source = failed_prepared_source(tmp_path, registered=registered)
    before = repository.get_run_with_order("source-run")
    original = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    sdk = MemoryS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        pending, _ = repository.reserve_publication_retry(source=before, job_id="prepare-publish-1", config=config, store=store)
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        result, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                 config=config, store=store, outcome="succeeded")
    assert result["status"] == "succeeded"
    assert result["s3_publication_settlement"]["source_verified"] is True
    assert result["summary"] == before["run"]["summary"]
    assert len(sdk.objects) == 3 and len(sdk.puts) == 3
    manifest = json.loads(next(value for key, value in sdk.objects.items() if key.endswith("manifest.json")))
    assert manifest["source_run_id"] == "source-run"
    assert repository.get_run_with_order("source-run") == before
    assert {name: (source / name).read_bytes() for name in original} == original
    assert not (tmp_path / pending["job_id"]).exists()


def test_continuous_delivery_failures_keep_preparation_root_and_all_ancestors(tmp_path):
    class LostManifestS3(MemoryS3):
        fail_manifest = True

        def put_object(self, **request):
            response = super().put_object(**request)
            if request["Key"].endswith("manifest.json") and self.fail_manifest:
                self.fail_manifest = False
                raise OSError("synthetic committed manifest response lost")
            return response

    repository, config, source = failed_prepared_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    original = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    sdk = LostManifestS3()
    parent = before
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        for index in (1, 2, 3):
            pending, _ = repository.reserve_publication_retry(source=parent, job_id=f"prepare-generation-{index}",
                                                              config=config, store=store)
            if index < 3:
                with pytest.raises((RuntimeError, OSError)):
                    publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
                repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]), config=None, outcome="failed")
            else:
                publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
                repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                              config=config, store=store, outcome="succeeded")
            assert repository.get_run_with_order(parent["run"]["job_id"]) == parent
            parent = repository.get_run_with_order(pending["job_id"])
    assert parent["run"]["status"] == "succeeded" and parent["run"]["attempt"] == 4
    assert [item["run_id"] for item in parent["run"]["s3_publication_retry"]["ancestors"]] == [
        "prepare-generation-2", "prepare-generation-1", "source-run"]
    assert parent["run"]["delivery_options"] == before["run"]["delivery_options"]
    assert len(sdk.objects) == 3
    assert sum(key.endswith("model.onnx") for key in sdk.puts) == 1
    assert repository.get_run_with_order("source-run") == before
    assert {name: (source / name).read_bytes() for name in original} == original


def test_prepared_retry_idempotence_and_concurrent_single_tip(tmp_path):
    import hashlib
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    from dsnnml.service.order_repository import OrderConflictError

    repository, config, _ = failed_prepared_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    sdk = MemoryS3()
    barrier = Barrier(2)
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        def reserve(key):
            job_id = "retry-" + hashlib.sha256(("source-run\0" + key).encode()).hexdigest()[:20]
            barrier.wait(timeout=10)
            try:
                return key, repository.reserve_publication_retry(source=before, job_id=job_id,
                    config=config, store=store, idempotency_key=key)
            except OrderConflictError:
                return key, None
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(reserve, ["one", "two"]))
        accepted = [(key, result) for key, result in results if result is not None]
        assert len(accepted) == 1
        key, (pending, replayed) = accepted[0]
        assert not replayed
        same, replayed = repository.reserve_publication_retry(source=before, job_id=pending["job_id"],
            config=config, store=store, idempotency_key=key)
        assert replayed and same == pending
    assert len(repository.list_runs()) == 2
    assert repository.get_run_with_order("source-run") == before
    assert not sdk.puts


def test_unknown_current_stop_observation_refuses_preparation_retry(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    from dsnnml.service.order_repository import OrderConflictError

    repository, config, _ = failed_prepared_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    def unavailable(*args, **kwargs):
        raise OSError("synthetic OS observation unavailable")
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
    sdk = MemoryS3()
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        with pytest.raises(OrderConflictError):
            repository.reserve_publication_retry(source=before, job_id="unknown-stop", config=config, store=store)
    assert repository.get_run("unknown-stop") is None
    assert repository.get_run_with_order("source-run") == before
    assert not sdk.puts


@pytest.mark.parametrize("registered", [False, True])
def test_actual_preparation_process_exit_recovers_only_original_publication(tmp_path, registered):
    repository, config, source = failed_prepared_source(tmp_path, registered=registered, owner_exit=True)
    before = repository.get_run_with_order("source-run")
    assert before["run"]["s3_publication_preparation"]["outcome"] == "process_exit"
    sdk = MemoryS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        pending, _ = repository.reserve_publication_retry(source=before, job_id="retry-real-exit", config=config, store=store)
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        closed, _ = repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                                  config=config, store=store, outcome="succeeded")
    assert closed["status"] == "succeeded" and len(sdk.objects) == 3
    assert repository.get_run_with_order("source-run") == before
    assert (source / "step.onnx").read_bytes() == b"abc"


def test_prepared_retry_final_settlement_rechecks_original_card(tmp_path):
    repository, config, source = failed_prepared_source(tmp_path)
    before = repository.get_run_with_order("source-run")
    sdk = MemoryS3()
    sdk.fail_card_once = False
    with S3RemoteArtifactStore(config.profile, client=sdk) as store:
        pending, _ = repository.reserve_publication_retry(source=before, job_id="final-recheck", config=config, store=store)
        publish(repository, expected=repository.get_run_with_order(pending["job_id"]), config=config, store=store)
        assert len(sdk.objects) == 3
        (source / "card.json").write_bytes(b"changed-after-upload")
        with pytest.raises(ValueError):
            repository.settle_publication(expected=repository.get_run_with_order(pending["job_id"]),
                                          config=config, store=store, outcome="succeeded")
        result = repository.get_run(pending["job_id"])
        assert result["status"] == "running" and "s3_publication_settlement" not in result
        assert repository.get_run_with_order("source-run") == before
