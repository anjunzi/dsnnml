"""Committed CNN source authority, observed through read-only semantic HTTP."""

import copy
import json
import sqlite3
import subprocess
from contextlib import closing

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.semantic_process_boundary import after_exit, worker_command
from tests.service.test_cnn_api import _request, _wait
from tests.service.test_cnn_design import apply_definition
from tests.service.test_cnn_resume import _data
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.fixture(scope="module", params=[False, True], ids=["builtin", "custom"])
def live_chain(tmp_path_factory, request):
    workspace = tmp_path_factory.mktemp("semantic-live-source")
    data = workspace / "data"
    data.mkdir()
    source_request = _request(_data(data / "cnn.npz"))
    parameters = source_request["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(input_variables=["temperature", "pressure"], output_variables=["mean_temperature", "mean_pressure"],
                      grid_height=3, grid_width=4, epochs=1)
    if request.param:
        apply_definition(parameters)
    source_request["delivery_options"] = {"onnx_simplify": False, "fmu_readiness_check": False}
    with TestClient(create_app(jobs_dir=workspace / "jobs")) as client:
        submitted = client.post("/production-orders", json=source_request)
        assert submitted.status_code == 202, submitted.text
        source_id = submitted.json()["job_id"]
        assert _wait(client, source_id)["status"] == "succeeded"
        validation = body(data / "sequence")
        preview = client.post(f"/jobs/{source_id}/cnn-temporal-source/validate", json=validation)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        graph = recipe(source_id, preview.json()["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = {**copy.deepcopy(OPTIONS), "epochs": 1}
        submitted = client.post("/production-orders", json={
            "name": "live source authority acceptance", "device": "cpu", "recipe_snapshot": graph,
            "requested_delivery_format": "onnx", "data_bindings": {"cnn.training_data": validation["artifact"]},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
        # Both successful Runs remain in the same instance's live cache.
        yield client, workspace / "jobs" / job, workspace / "jobs" / source_id, data


@pytest.mark.parametrize("fault", ["status", "order_binding"])
@pytest.mark.parametrize("timing", ["before", "after"])
def test_changed_source_authority_cannot_use_cached_success(live_chain, fault, timing, monkeypatch):
    client, root, source, data = live_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    baseline = client.post(endpoint)
    assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified", baseline.text
    before = files(root), files(source), files(data)
    public_paths = ["/jobs", "/production-orders", f"/jobs/{root.name}/events", f"/jobs/{source.name}/events"]
    public = {path: client.get(path).json() for path in public_paths}
    database = root.parent / "control_plane.sqlite3"
    with closing(sqlite3.connect(str(database))) as connection:
        saved = connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (source.name,)).fetchone()[0]
    changed = json.loads(saved)
    source_order_id = changed["order_id"]
    if fault == "status":
        changed["status"] = "failed"
    else:
        # Point the source Run at another real order while keeping its row and
        # JSON internally consistent. The old cached order must not be used.
        changed["order_id"] = client.get(f"/jobs/{root.name}").json()["order_id"]
    changed_rows = []
    def commit_change():
        # Real storage fault on this fixture's source. Do not alter the local
        # successful snapshot or the manager cache to hide the discrepancy.
        with closing(sqlite3.connect(str(database))) as connection, connection:
            assert connection.execute("UPDATE training_runs SET status_json=?, order_id=? WHERE job_id=? AND status_json=?",
                                      (json.dumps(changed), changed["order_id"], source.name, saved)).rowcount == 1
        changed_rows.append(source.name)
    original_popen = subprocess.Popen
    def after_child(args, **kwargs):
        command, _ = worker_command(args)
        child = original_popen(args, **kwargs)
        if command is not None:
            after_exit(child, commit_change)
        return child
    try:
        with monkeypatch.context() as boundary:
            if timing == "before":
                commit_change()
            else:
                boundary.setattr(subprocess, "Popen", after_child)
            response = client.post(endpoint)
        assert changed_rows == [source.name]
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "invalid", report
        assert report["issues"][0]["code"] == ("FILES_NOT_VERIFIED" if timing == "before" else "SEMANTICS_CHANGED")
        assert report["checks"] == [] and report["source_identity"] is None
        assert not report["training_performed"] and not report["cleanup_allowed"]
        assert (files(root), files(source), files(data)) == before
    finally:
        with closing(sqlite3.connect(str(database))) as connection, connection:
            connection.execute("UPDATE training_runs SET status_json=?, order_id=? WHERE job_id=?",
                               (saved, source_order_id, source.name))
    assert client.post(endpoint).json() == baseline.json()
    assert (files(root), files(source), files(data)) == before
    assert {path: client.get(path).json() for path in public_paths} == public


def test_unavailable_readonly_authority_is_incomplete_and_releases_slot(live_chain, monkeypatch):
    client, root, source, data = live_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    baseline = client.post(endpoint)
    assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified", baseline.text
    before = files(root), files(source), files(data)
    paths = ["/jobs", "/production-orders", f"/jobs/{root.name}/events", f"/jobs/{source.name}/events"]
    public = {path: client.get(path).json() for path in paths}
    original_connect = sqlite3.connect
    failures = []
    def unavailable(*args, **kwargs):
        if "mode=ro" in str(args[0]):
            failures.append(True)
            # Explicit database-driver fault, not an internal reader mock or
            # a claim that this machine's permissions actually failed.
            raise sqlite3.OperationalError("owned authority read unavailable")
        return original_connect(*args, **kwargs)
    with monkeypatch.context() as boundary:
        boundary.setattr(sqlite3, "connect", unavailable)
        response = client.post(endpoint)
    assert failures
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "incomplete" and report["issues"][0]["code"] == "SEMANTICS_FAILED"
    assert report["checks"] == [] and report["source_identity"] is None
    assert not report["training_performed"] and not report["cleanup_allowed"]
    assert "owned authority read unavailable" not in response.text and str(root) not in response.text
    assert client.post(endpoint).json() == baseline.json()
    assert (files(root), files(source), files(data)) == before
    assert {path: client.get(path).json() for path in paths} == public
