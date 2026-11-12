"""Eight actual Runs, ancestor corruption and queued recheck through HTTP.

Only temporary fixture authority is faulted, then restored byte-for-byte as JSON
values. No replacement credential is created and no prior checkpoint is skipped.
"""

import copy
import json
import os
from concurrent.futures import Future

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.onnx_process_authority import FIELD
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.pod_process_identity import capture_pod_process
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_import_hard_exit import _model_state, _preserved_files, _runner
from tests.service.test_onnx_import_order import order_for
from tests.service.test_onnx_initialization_store import create_registration


@pytest.fixture(scope="module")
def registration(tmp_path_factory):
    return create_registration(tmp_path_factory.mktemp("ancestor-import"), 2)


def _write_fixture_run(repository, run):
    # Storage fault injection only. Never expose this as an API or repair path.
    with repository._connect() as connection:
        connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                           (json.dumps(run), run["job_id"]))


def _fault(run, name):
    changed = copy.deepcopy(run)
    if name == "missing":
        changed.pop(FIELD)
        return changed
    value = changed[FIELD]
    node = value["processes"]["node"]
    if name == "digest":
        node["process"]["sha256"] = "0" * 64
    elif name == "request-format":
        node["request_sha256"] = "z" * 64
    elif name == "nonce-format":
        value["nonce"] = None
    elif name == "live":
        node["process"] = capture_pod_process(os.getpid())
    elif name == "owner-active":
        value["returned"] = False
    else:
        assert name == "lineage"
        changed["source_job_id"] = "unrelated-source"
    return changed


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_eight_runs_require_root_and_middle_stopped_evidence(tmp_path, registration, monkeypatch, mode):
    jobs, order = order_for(tmp_path, registration)
    repository = ProductionOrderRepository(jobs)
    sources, rows, files, public = [], {}, {}, {}
    windows = ("export_write", "partial_publish", "model_publish", "before_receipt",
               "export_write", "partial_publish", "before_receipt")
    for attempt, window in enumerate(windows, 1):
        marker = tmp_path / ("exit-" + str(attempt) + ".json")
        with TestClient(create_app(jobs_dir=jobs, execution_mode=mode, runner=_runner(marker, window))) as client:
            response = (client.post("/jobs/" + sources[-1] + "/retry", json={"idempotency_key": "next"})
                        if sources else client.post("/production-orders", json=order))
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            failed = _wait(client, identifier)
            assert failed["status"] == "failed" and "exitcode=73" in failed["error"], failed
            assert failed["attempt"] == attempt
            assert json.loads(marker.read_text())["run_id"] == identifier
            epochs = [e["epoch"] for e in client.get("/jobs/" + identifier + "/events").json() if e["event"] == "epoch"]
            assert epochs == ([1, 2] if not sources else [])
            if sources:
                assert failed["source_job_id"] == sources[-1] and failed["root_job_id"] == sources[0]
                start = next(e for e in client.get("/jobs/" + identifier + "/events").json() if e["event"] == "run_start")
                assert start["resumed_from_epoch"] == 2 and start["resume_source_job_id"] == sources[-1]
            assert client.get("/jobs/" + identifier + "/model").status_code == 409
            sources.append(identifier)
            public[identifier] = failed
        rows[identifier] = repository.get_run_with_order(identifier)["run"]
        files[identifier] = _preserved_files(jobs / identifier)

    source = sources[-1]
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        for ancestor in (sources[0], sources[3]):
            for name in ("missing", "digest", "request-format", "nonce-format", "live", "owner-active", "lineage"):
                original = rows[ancestor]
                changed = _fault(original, name)
                try:
                    _write_fixture_run(repository, changed)
                    before = client.get("/jobs").json()
                    body = {"idempotency_key": ancestor + "-" + name}
                    preview = client.post("/jobs/" + source + "/retry/validate", json=body)
                    assert preview.status_code == 200 and not preview.json()["eligible"], (ancestor, name, preview.text)
                    assert preview.json()["issues"][0]["code"] == "ONNX_RECOVERY_NOT_READY"
                    rejected = client.post("/jobs/" + source + "/retry", json=body)
                    assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "ONNX_RECOVERY_NOT_READY"
                    assert client.get("/jobs").json() == before
                    assert repository.get_run_with_order(ancestor)["run"] == changed
                finally:
                    _write_fixture_run(repository, original)

            # The same ancestor is faulted after admission; execute the real
            # callback without allowing an alternate runner or fresh fallback.
            queued = []
            def capture(fn, *args):
                queued.append((fn, args))
                return Future()
            with monkeypatch.context() as patch:
                patch.setattr(client.app.state.manager._pool, "submit", capture)
                response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "queued-" + ancestor})
            assert response.status_code == 202, response.text
            blocked = response.json()["job_id"]
            try:
                _write_fixture_run(repository, _fault(rows[ancestor], "missing"))
                fn, args = queued.pop()
                fn(*args)
                stopped = _wait(client, blocked)
                assert stopped["status"] == "failed" and "停止凭据" in stopped["error"], stopped
                assert FIELD not in repository.get_run_with_order(blocked)["run"]
                assert not [e for e in client.get("/jobs/" + blocked + "/events").json() if e["event"] == "epoch"]
                assert client.get("/jobs/" + blocked + "/model").status_code == 409
            finally:
                _write_fixture_run(repository, rows[ancestor])

        body = {"idempotency_key": "eighth-delivery"}
        preview = client.post("/jobs/" + source + "/retry/validate", json=body)
        assert preview.json()["eligible"] and "onnx_stopped_lineage" in preview.json()["checked"]
        response = client.post("/jobs/" + source + "/retry", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        restored = _wait(client, target)
        assert restored["status"] == "succeeded" and restored["attempt"] == 8, restored
        assert restored["source_job_id"] == source and restored["root_job_id"] == sources[0]
        assert restored["summary"]["resume_source_job_id"] == source and restored["summary"]["resumed_from_epoch"] == 2
        assert not [e for e in client.get("/jobs/" + target + "/events").json() if e["event"] == "epoch"]
        model = client.get("/jobs/" + target + "/model")
        assert model.status_code == 200
        assert client.post("/jobs/" + source + "/retry", json=body).json()["job_id"] == target
        assert len(client.get("/jobs").json()["jobs"]) == 10  # Eight lineage Runs + two rejected queued branches.
        for ancestor in sources:
            assert client.get("/jobs/" + ancestor).json() == public[ancestor]
            assert repository.get_run_with_order(ancestor)["run"] == rows[ancestor]
            assert _preserved_files(jobs / ancestor) == files[ancestor]
        baseline = copy.deepcopy(order)
        baseline["order_id"] = "eight-run-continuous-baseline"
        response = client.post("/production-orders", json=baseline)
        assert response.status_code == 202, response.text
        reference = response.json()["job_id"]
        assert _wait(client, reference)["status"] == "succeeded"
        assert _model_state(model.content) == _model_state(client.get("/jobs/" + reference + "/model").content)
