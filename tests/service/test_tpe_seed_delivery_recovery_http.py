"""Real HTTP delivery recovery; workers forbid optimizer updates in delivery."""

import json
import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path
from dsnnml.service.app import create_app


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU recovery HTTP")
@pytest.mark.parametrize("stage,delivery_failures,import_failure", [
    ("export", 0, False), ("publication", 0, False), ("publication", 1, False), ("export", 1, True),
    ("export", 2, True),
    ("export", 3, "mixed"),
    ("export", 1, "budget"),
    ("export", 1, "tamper"),
])
def test_failed_delivery_recovers_in_new_run_without_retraining(tmp_path, monkeypatch, stage, delivery_failures, import_failure):
    from dsnnml.service import tpe_seed_root_execution as execution
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_export_dispatch import (
        _failed_export_worker,
        _no_training_export_worker,
    )
    from tests.service.test_tpe_seed_publication_dispatch import (
        _no_training_publication_worker,
        _partial_publication_worker,
    )
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    original = fixtures.order_fixture
    def budget(path):
        value = original(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"].update(max_reserved_epochs=12, timeout_seconds=3600)
        return value
    monkeypatch.setattr(fixtures, "order_fixture", budget)
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        repository = fixtures.registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="root failed")
        def await_job(run_id):
            with app.state.manager._lock:
                future = app.state.manager._futures.get(run_id)
            if future is not None:
                future.result(timeout=3600)
            return client.get("/jobs/" + run_id).json()
        with monkeypatch.context() as patch:
            if stage == "export":
                patch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _failed_export_worker)
            else:
                patch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker", _partial_publication_worker)
            first = client.post("/cnn/tpe/seeded/jobs/run/retry", json={"idempotency_key": "first"})
            assert first.status_code == 202, first.text
            parent = first.json()["job_id"]
            assert await_job(parent)["status"] == "failed"
        ancestors = {"run": _files(tmp_path / "run"), parent: _files(tmp_path / parent)}
        completed_training_source = parent
        prior_import_charge = 0.
        monkeypatch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _no_training_export_worker)
        monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker", _no_training_publication_worker)
        for generation in range(delivery_failures):
            fails_import = bool(import_failure) and not (import_failure == "mixed" and generation == 1)
            with monkeypatch.context() as patch:
                if fails_import:
                    original_open = Path.open
                    original_clock = time.monotonic
                    clock_offset = [0.]
                    if import_failure == "budget":
                        patch.setattr(time, "monotonic", lambda: original_clock() + clock_offset[0])
                    def fail_checkpoint(path, mode="r", *args, **kwargs):
                        if mode == "xb" and path.suffix == ".pt" and "checkpoints" in path.parts:
                            if import_failure == "budget":
                                clock_offset[0] = 3601.
                                return original_open(path, mode, *args, **kwargs)
                            raise OSError("injected partial checkpoint import failure")
                        return original_open(path, mode, *args, **kwargs)
                    patch.setattr(Path, "open", fail_checkpoint)
                else:
                    patch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker",
                                  _partial_publication_worker)
                failed = client.post("/cnn/tpe/seeded/jobs/" + parent + "/retry",
                                     json={"idempotency_key": "delivery-failure-" + str(generation)})
                assert failed.status_code == 202, failed.text
                parent = failed.json()["job_id"]
                status = await_job(parent)
                assert status["status"] == "failed", status
                assert ("time budget exhausted" if import_failure == "budget" else
                        "injected partial checkpoint import failure" if fails_import else
                        "owned partial publication failure") in status["error"]
                if fails_import:
                    assert list((tmp_path / parent).rglob("*-resume.json"))
                    assert not list((tmp_path / parent).rglob("*.onnx"))
                    terminal = json.loads((tmp_path / parent / "seeded-tpe-delivery-recovery.json").read_bytes())["terminal"]
                    assert terminal["phase"] == "import_failed" and terminal["reserved_epochs"] == 9
                    assert terminal["numerical_source_run_id"] == completed_training_source
                    assert terminal["training_performed"] is False
                    assert terminal["charged_seconds"] > prior_import_charge
                    if import_failure == "budget":
                        assert terminal["error_type"] == "TimeoutError"
                        assert terminal["remaining_seconds"] == 0 and terminal["charged_seconds"] >= 3600
                    else:
                        assert terminal["remaining_seconds"] == pytest.approx(3600 - terminal["charged_seconds"])
                    prior_import_charge = terminal["charged_seconds"]
                elif import_failure == "mixed":
                    # A completed import can supply the next numerical source;
                    # the intervening failed import must never supply weights.
                    terminal = json.loads((tmp_path / parent / "seeded-tpe-delivery-recovery.json").read_bytes())["terminal"]
                    assert terminal["phase"] == "delivery_ready" and terminal["reserved_epochs"] == 9
                    assert terminal["numerical_source_run_id"] == completed_training_source
                    assert terminal["training_performed"] is False
                    assert terminal["charged_seconds"] > prior_import_charge
                    assert terminal["remaining_seconds"] == pytest.approx(3600 - terminal["charged_seconds"])
                    completed_training_source = parent
                    prior_import_charge = terminal["charged_seconds"]
                ancestors[parent] = _files(tmp_path / parent)
        url = "/cnn/tpe/seeded/jobs/" + parent + "/retry"
        body = {"idempotency_key": "delivery-only", "reason": "交付恢复"}
        if import_failure == "tamper":
            paths = [tmp_path / "run/order.json", tmp_path / completed_training_source / "order.json",
                     tmp_path / completed_training_source / "seeded-tpe-delivery/terminal.json",
                     tmp_path / parent / "seeded-tpe-delivery-recovery.json"]
            for owner in ("run", completed_training_source):
                # Export attempts can leave unrelated checkpoint copies under
                # seeded-tpe-delivery. Tamper the actual numerical journal's
                # source, not an unused partial export artifact.
                manifest = next((tmp_path / owner / "tpe").rglob("*-resume.json"))
                paths.append(manifest.parent / json.loads(manifest.read_bytes())["checkpoint_file"])
            directories = {path.name for path in tmp_path.iterdir() if path.is_dir()}
            for path in paths:
                path = io_path(path)
                original = path.read_bytes()
                if path.suffix == ".pt":
                    changed = original + b"checkpoint tampered"
                else:
                    value = json.loads(original)
                    if path.name == "order.json":
                        value["order_name"] = "tampered frozen ancestor"
                    elif path.name == "terminal.json":
                        value["charged_seconds"] += 1
                    else:
                        value["terminal"]["reserved_epochs"] -= 1
                    changed = json.dumps(value).encode("utf-8")
                path.write_bytes(changed)
                try:
                    rejected = client.post(url, json=body)
                    assert rejected.status_code == 422, (str(path), rejected.text)
                    assert path.read_bytes() == changed  # No automatic repair.
                    assert {entry.name for entry in tmp_path.iterdir() if entry.is_dir()} == directories
                finally:
                    path.write_bytes(original)
                for ancestor, files in ancestors.items():
                    assert _files(tmp_path / ancestor) == files
            # The ordinary success path below must still work with the same
            # key after restoring exact evidence, ruling out unrelated refusal.
        if import_failure == "budget":
            # Exhaustion must be rejected before registering or dispatching a
            # fresh child, not accepted then stranded with no execution credit.
            directories = {path.name for path in tmp_path.iterdir() if path.is_dir()}
            for _ in range(2):
                rejected = client.post(url, json=body)
                assert rejected.status_code == 422, rejected.text
            assert {path.name for path in tmp_path.iterdir() if path.is_dir()} == directories
            for ancestor, files in ancestors.items():
                assert _files(tmp_path / ancestor) == files
            return
        response = client.post(url, json=body)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        assert child != parent and response.json()["attempt"] == 3 + delivery_failures
        assert await_job(child)["status"] == "succeeded"
        if import_failure:
            terminal = json.loads((tmp_path / child / "seeded-tpe-delivery-recovery.json").read_bytes())["terminal"]
            assert terminal["phase"] == "delivery_ready" and terminal["reserved_epochs"] == 9
            assert terminal["numerical_source_run_id"] == completed_training_source
            assert terminal["training_performed"] is False and terminal["charged_seconds"] > prior_import_charge
        replay = client.post(url, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == child and replay.json()["status"] == "succeeded"
        for ancestor, files in ancestors.items():
            assert _files(tmp_path / ancestor) == files
