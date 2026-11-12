"""HTTP denial uses server authority, never terminal status or client claims."""

import copy
import json
from concurrent.futures import Future

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.onnx_process_authority import FIELD
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.pod_process_identity import capture_pod_process
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_import_hard_exit import _preserved_files, _runner
from tests.service.test_onnx_import_order import order_for
from tests.service.test_onnx_initialization_store import create_registration


@pytest.mark.parametrize("fixed_statistics", [False, True], ids=["raw", "fixed"])
def test_import_retry_denies_unknown_changed_and_live_process_evidence(tmp_path, monkeypatch, fixed_statistics):
    import os

    (tmp_path / "registration").mkdir()
    if fixed_statistics:
        from dsnnml.service.onnx_initialization_store import OnnxInitializationStore
        from tests.service.test_onnx_normalized_api import registration_body

        body = registration_body(tmp_path / "registration")
        registry_jobs = tmp_path / "registration/jobs"
        with TestClient(create_app(jobs_dir=registry_jobs)) as client:
            response = client.post("/onnx-initializations", json=body)
            assert response.status_code == 201, response.text
            registration = (OnnxInitializationStore(registry_jobs / ".onnx-initializations"), response.json())
    else:
        registration = create_registration(tmp_path / "registration", 2)
    jobs, order = order_for(tmp_path, registration)
    if fixed_statistics:
        order["initialization_source"].update(contract="onnx-cnn-normalized-initialization-v1",
                                              normalization="fixed_source_constants")
    with TestClient(create_app(jobs_dir=jobs, runner=_runner(tmp_path / "exit.json", "partial_publish"))) as client:
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        # A warm manager's terminal cache cannot replace missing server authority.
        owner_repository = client.app.state.manager._orders
        saved = owner_repository.get_run_with_order(source)["run"]
        with owner_repository._connect() as connection:
            connection.execute("DELETE FROM training_runs WHERE job_id = ?", (source,))
        try:
            preview = client.post("/jobs/" + source + "/retry/validate", json={})
            assert not preview.json()["eligible"]
            assert preview.json()["issues"][0]["code"] == "ONNX_RECOVERY_NOT_READY"
            rejected = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "missing-authority"})
            assert rejected.status_code == 409 and "ONNX_RECOVERY_NOT_READY" in rejected.text
            assert owner_repository.list_runs() == []
        finally:
            with owner_repository._connect() as connection:
                owner_repository._upsert_run(connection, saved)
    repository = ProductionOrderRepository(jobs)
    original = repository.get_run_with_order(source)["run"]
    preserved = _preserved_files(jobs / source)

    def write(run):
        # Corrupt ONLY this fixture's authority storage. Public status writers
        # deliberately cannot introduce, replace or remove this private journal.
        with repository._connect() as connection:
            connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                               (json.dumps(run), source))

    changes = []
    missing = copy.deepcopy(original)
    missing.pop(FIELD)
    changes.append(("legacy-missing", missing))
    for name in ("binding", "digest", "intent", "live", "missing-node", "owner-active",
                 "request-format", "nonce-format"):
        changed = copy.deepcopy(original)
        value = changed[FIELD]
        node = value["processes"]["node"]
        if name == "binding":
            value["binding"] = "0" * 64
        elif name == "digest":
            node["process"]["sha256"] = "0" * 64
        elif name == "intent":
            node["state"] = "intent"
        elif name == "live":
            node["process"] = capture_pod_process(os.getpid())
        elif name == "missing-node":
            value["processes"] = {}
        elif name == "owner-active":
            value["returned"] = False
        elif name == "request-format":
            node["request_sha256"] = "z" * 64
        else:
            value["nonce"] = None
        changes.append((name, changed))
    try:
        for name, changed in changes:
            write(changed)
            with TestClient(create_app(jobs_dir=jobs)) as client:
                before = client.get("/jobs").json()
                body = {"idempotency_key": name}
                preview = client.post("/jobs/" + source + "/retry/validate", json=body)
                assert preview.status_code == 200 and not preview.json()["eligible"], (name, preview.text)
                assert preview.json()["issues"][0]["code"] == "ONNX_RECOVERY_NOT_READY"
                submitted = client.post("/jobs/" + source + "/retry", json=body)
                assert submitted.status_code == 409, (name, submitted.text)
                assert "ONNX_RECOVERY_NOT_READY" in submitted.text
                assert client.get("/jobs").json() == before
                assert repository.get_run_with_order(source)["run"] == changed
                assert _preserved_files(jobs / source) == preserved
    finally:
        write(original)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        preview = client.post("/jobs/" + source + "/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "onnx_stopped_lineage" in preview.json()["checked"]
    repository.upsert_run({**original, FIELD: {"forged": True}})
    assert repository.get_run_with_order(source)["run"][FIELD] == original[FIELD]
    # Change evidence after HTTP admission but before the real queued callback.
    # Only the queue scheduling boundary is held; admission and execution are real.
    with TestClient(create_app(jobs_dir=jobs)) as client:
        queued = []
        def capture(fn, *args):
            queued.append((fn, args))
            return Future()
        with monkeypatch.context() as patch:
            patch.setattr(client.app.state.manager._pool, "submit", capture)
            response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "queued-change"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        try:
            write(missing)
            fn, args = queued.pop()
            fn(*args)
            result = _wait(client, target)
            assert result["status"] == "failed" and "停止凭据" in result["error"], result
            assert FIELD not in repository.get_run_with_order(target)["run"]
            assert not [e for e in client.get("/jobs/" + target + "/events").json() if e["event"] == "epoch"]
            assert client.get("/jobs/" + target + "/model").status_code == 409
            assert _preserved_files(jobs / source) == preserved
        finally:
            write(original)
