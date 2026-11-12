"""Actual root delivery failure proof; no retry admission or training recovery."""

import json
import os
import time
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root")
@pytest.mark.parametrize("stage", ["export", "publication"])
def test_root_export_failure_is_readonly_proved_and_unknown_bill_rejected(tmp_path, monkeypatch, stage):
    from dsnnml.service import tpe_seed_root_export_supervision as export
    from dsnnml.service import tpe_seed_root_publication_supervision as publication
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
    from dsnnml.service.tpe_seed_root_delivery_failure import (
        close_seeded_root_delivery_failure,
        inspect_seeded_root_delivery_failure,
    )
    from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
    from dsnnml.service.tpe_seed_root_export_settlement import ROOT_EXPORT_SETTLEMENT_FIELD
    from dsnnml.service.tpe_seed_root_publication_settlement import (
        ROOT_PUBLICATION_SETTLEMENT_FIELD,
    )
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_root_execution import registered_root
    from tests.service.test_tpe_seed_root_export_supervision import _failed_export
    from tests.service.test_tpe_seed_root_publication_supervision import _failed

    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    if stage == "export":
        monkeypatch.setattr(export, "_root_export_worker", _failed_export)
        with pytest.raises(NodeExecutionError):
            export.execute_owned_root_export(repository, tmp_path, "run")
    else:
        export.execute_owned_root_export(repository, tmp_path, "run")
        monkeypatch.setattr(publication, "_root_publication_worker", _failed)
        with pytest.raises(NodeExecutionError):
            publication.execute_owned_root_publication(repository, tmp_path, "run")
    before = repository.get_run_with_order("run")
    files = _files(tmp_path / "run")
    field = ROOT_EXPORT_SETTLEMENT_FIELD if stage == "export" else ROOT_PUBLICATION_SETTLEMENT_FIELD
    bill = before["run"][field]
    proof = inspect_seeded_root_delivery_failure(repository, tmp_path, "run")
    assert proof["stage"] == stage and proof["phase"] == "failed"
    assert proof["reserved_epochs"] == 8
    assert proof["charged_seconds"] == bill["charged_seconds"]
    assert proof["remaining_seconds"] == bill["remaining_seconds"]
    assert not proof["training_performed"] and not proof["recovery_authorized"]
    assert inspect_seeded_root_delivery_failure(repository, tmp_path, "run") == proof
    assert repository.get_run_with_order("run") == before
    assert _files(tmp_path / "run") == files
    # Controlled record mutation must not turn commit uncertainty into failure.
    with repository._connect() as connection:
        repository._upsert_run(connection, {**before["run"], field:
            {**bill, "phase": "commit_uncertain"}})
    with pytest.raises(ValueError, match="failed owned settlement"):
        inspect_seeded_root_delivery_failure(repository, tmp_path, "run")
    assert _files(tmp_path / "run") == files
    with repository._connect() as connection:
        repository._upsert_run(connection, before["run"])
    final, replayed = close_seeded_root_delivery_failure(repository, tmp_path, "run", error="delivery failed")
    assert final["status"] == "failed" and not replayed
    assert final[field] == bill
    closed_files = _files(tmp_path / "run")
    closed = inspect_seeded_root_delivery_failure(repository, tmp_path, "run", _closed=True)
    assert {k: v for k, v in closed.items() if k != "authority_sha256"} == {
        k: v for k, v in proof.items() if k != "authority_sha256"}
    assert close_seeded_root_delivery_failure(repository, tmp_path, "run", error="delivery failed") == (final, True)
    assert _files(tmp_path / "run") == closed_files
    assert all(closed_files[key] == value for key, value in files.items() if key != "status.json")


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root HTTP recovery")
@pytest.mark.parametrize("stage,scenario", [
    ("export", "success"), ("publication", "success"),
    ("export", "tamper"), ("export", "multigeneration"), ("export", "budget"),
])
def test_closed_root_delivery_recovers_via_http_without_training(
        tmp_path, monkeypatch, stage, scenario, *, timeout_seconds=3600, failure_stages=None,
        before_final_retry=None):
    if failure_stages is not None:
        assert scenario == "multigeneration"
        assert failure_stages and all(item in {"import", "export", "publication"} for item in failure_stages)
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_seed_root_export_supervision as export
    from dsnnml.service import tpe_seed_root_publication_supervision as publication
    from dsnnml.service.app import create_app
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
    from dsnnml.service.tpe_seed_root_delivery_failure import close_seeded_root_delivery_failure
    from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_export_dispatch import _no_training_export_worker
    from tests.service.test_tpe_seed_publication_dispatch import _no_training_publication_worker
    from tests.service.test_tpe_seed_root_export_supervision import _failed_export
    from tests.service.test_tpe_seed_root_publication_supervision import _failed

    original_order = fixtures.order_fixture

    def order(path):
        value = original_order(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = timeout_seconds
        return value

    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = fixtures.registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserve_seeded_root_delivery(repository, tmp_path, "run")
    if stage == "export":
        monkeypatch.setattr(export, "_root_export_worker", _failed_export)
        with pytest.raises(NodeExecutionError):
            export.execute_owned_root_export(repository, tmp_path, "run")
    else:
        export.execute_owned_root_export(repository, tmp_path, "run")
        monkeypatch.setattr(publication, "_root_publication_worker", _failed)
        with pytest.raises(NodeExecutionError):
            publication.execute_owned_root_publication(repository, tmp_path, "run")
    close_seeded_root_delivery_failure(repository, tmp_path, "run", error="delivery failed")
    ancestor = repository.get_run_with_order("run")
    files = _files(tmp_path / "run")
    monkeypatch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _no_training_export_worker)
    monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker",
                        _no_training_publication_worker)
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        def await_job(run_id):
            with app.state.manager._lock:
                future = app.state.manager._futures.get(run_id)
            if future is not None:
                future.result(timeout=3600)
            return client.get("/jobs/" + run_id).json()

        parent, numerical_source = "run", "run"
        ancestors = {"run": files}
        ancestor_records = {"run": ancestor}
        if scenario == "tamper":
            from dsnnml._paths import io_path

            root = tmp_path / "run"
            manifest = next((root / "tpe").rglob("*-resume.json"))
            checkpoint = manifest.parent / json.loads(manifest.read_bytes())["checkpoint_file"]
            paths = [root / "order.json", root / "status.json",
                     root / "seeded-tpe-root-delivery-failure-completion/entry.json",
                     root / "seeded-tpe-delivery/terminal.json", checkpoint]
            directories = {p.name for p in tmp_path.iterdir() if p.is_dir()}
            for path in paths:
                path = io_path(path)
                original = path.read_bytes()
                if path.suffix == ".pt":
                    changed = original + b"tampered checkpoint"
                else:
                    value = json.loads(original)
                    key = "order_name" if path.name == "order.json" else "error"
                    if path.name == "terminal.json":
                        value["charged_seconds"] += 1
                    else:
                        value[key] = "tampered closure or ancestor"
                    changed = json.dumps(value).encode()
                path.write_bytes(changed)
                try:
                    rejected = client.post("/cnn/tpe/seeded/jobs/run/retry", json={"idempotency_key": "delivery"})
                    assert rejected.status_code == 422, (str(path), rejected.text)
                    assert path.read_bytes() == changed
                    assert {p.name for p in tmp_path.iterdir() if p.is_dir()} == directories
                finally:
                    path.write_bytes(original)
                assert _files(root) == files
        if scenario in {"multigeneration", "budget"}:
            from tests.service.test_tpe_seed_export_dispatch import _failed_export_worker
            from tests.service.test_tpe_seed_publication_dispatch import _partial_publication_worker

            previous_charge = 0.
            stages = failure_stages or (("import", "publication") if scenario == "multigeneration" else ("import",))
            for generation, failure_stage in enumerate(stages):
                with monkeypatch.context() as patch:
                    if failure_stage == "import":
                        original_open, original_clock = Path.open, time.monotonic
                        offset = [0.]
                        if scenario == "budget":
                            patch.setattr(time, "monotonic", lambda: original_clock() + offset[0])

                        def fail_import(path, mode="r", *args, **kwargs):
                            if mode == "xb" and path.suffix == ".pt" and "checkpoints" in path.parts:
                                if scenario == "budget":
                                    offset[0] = 3601.
                                    return original_open(path, mode, *args, **kwargs)
                                raise OSError("injected root descendant import failure")
                            return original_open(path, mode, *args, **kwargs)

                        patch.setattr(Path, "open", fail_import)
                    elif failure_stage == "export":
                        patch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker",
                                      _failed_export_worker)
                    else:
                        patch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker",
                                      _partial_publication_worker)
                    failed = client.post("/cnn/tpe/seeded/jobs/" + parent + "/retry",
                                         json={"idempotency_key": "generation-" + str(generation)})
                    assert failed.status_code == 202, failed.text
                    parent = failed.json()["job_id"]
                    status = await_job(parent)
                    assert status["status"] == "failed", status
                    if scenario != "budget":
                        expected_error = {
                            "import": "injected root descendant import failure",
                            "export": "owned ONNX failure",
                            "publication": "owned partial publication failure",
                        }[failure_stage]
                        assert expected_error in status["error"], status
                terminal = repository.get_run(parent)["tpe_seed_delivery_recovery"]
                assert terminal["phase"] == ("import_failed" if failure_stage == "import" else "delivery_ready")
                assert terminal["training_performed"] is False and terminal["reserved_epochs"] == 8
                assert terminal["numerical_source_run_id"] == numerical_source
                assert terminal["charged_seconds"] > previous_charge
                assert terminal["remaining_seconds"] == pytest.approx(max(0., timeout_seconds - terminal["charged_seconds"]))
                previous_charge = terminal["charged_seconds"]
                if failure_stages is not None:
                    current = repository.get_run(parent)
                    bill = current.get("tpe_seed_publication_settlement", current.get("tpe_seed_export_settlement", terminal))
                    assert bill["reserved_epochs"] == 8 and bill["charged_seconds"] >= previous_charge
                    assert bill["remaining_seconds"] == pytest.approx(max(0., timeout_seconds - bill["charged_seconds"]))
                    previous_charge = bill["charged_seconds"]
                    for run_id, snapshot in ancestors.items():
                        assert _files(tmp_path / run_id) == snapshot
                        assert repository.get_run_with_order(run_id) == ancestor_records[run_id]
                ancestors[parent] = _files(tmp_path / parent)
                ancestor_records[parent] = repository.get_run_with_order(parent)
                if failure_stage != "import":
                    numerical_source = parent
            if scenario == "budget":
                assert terminal["remaining_seconds"] == 0 and terminal["error_type"] == "TimeoutError"
                directories = {p.name for p in tmp_path.iterdir() if p.is_dir()}
                for _ in range(2):
                    rejected = client.post("/cnn/tpe/seeded/jobs/" + parent + "/retry",
                                           json={"idempotency_key": "delivery"})
                    assert rejected.status_code == 422, rejected.text
                assert {p.name for p in tmp_path.iterdir() if p.is_dir()} == directories
                for run_id, snapshot in ancestors.items():
                    assert _files(tmp_path / run_id) == snapshot
                assert repository.get_run_with_order("run") == ancestor
                return
        if before_final_retry is not None:
            before_final_retry(client, repository, tmp_path, parent, ancestors)
        url = "/cnn/tpe/seeded/jobs/" + parent + "/retry"
        response = client.post(url, json={"idempotency_key": "delivery"})
        assert response.status_code == 202, response.text
        child_id = response.json()["job_id"]
        status = await_job(child_id)
        assert status["status"] == "succeeded", status
        child = repository.get_run(child_id)
        recovered = child["tpe_seed_delivery_recovery"]
        assert recovered["training_performed"] is False and recovered["reserved_epochs"] == 8
        assert recovered["numerical_source_run_id"] == numerical_source
        assert recovered["charged_seconds"] > recovered["source"]["charged_seconds"]
        assert recovered["remaining_seconds"] < recovered["source"]["remaining_seconds"]
        assert recovered["remaining_seconds"] == pytest.approx(timeout_seconds - recovered["charged_seconds"])
        if failure_stages is not None:
            assert len(repository.list_runs()) == len(failure_stages) + 2
            final_bill = child["tpe_seed_finalization"]
            assert final_bill["phase"] == "completed" and final_bill["reserved_epochs"] == 8
            assert final_bill["charged_seconds"] > previous_charge
            assert final_bill["remaining_seconds"] == pytest.approx(timeout_seconds - final_bill["charged_seconds"])
        replay = client.post(url, json={"idempotency_key": "delivery"})
        assert replay.status_code == 202 and replay.json()["job_id"] == child_id
        assert repository.get_run(child_id) == child
        for run_id, snapshot in ancestors.items():
            assert _files(tmp_path / run_id) == snapshot
            assert repository.get_run_with_order(run_id) == ancestor_records[run_id]
    assert repository.get_run_with_order("run") == ancestor
    assert _files(tmp_path / "run") == files
