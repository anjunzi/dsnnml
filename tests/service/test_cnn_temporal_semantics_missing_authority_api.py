"""Missing authority cannot be reconstructed from successful files or cache."""

import json
import sqlite3
from contextlib import closing

import pytest

from tests.service.test_cnn_temporal_semantics_source_authority_api import live_chain as live_chain
from tests.service.test_cnn_temporal_source import files


@pytest.mark.parametrize("role", ["source", "root"])
def test_missing_run_does_not_fall_back_to_files_or_cache(live_chain, role):
    client, root, source, data = live_chain
    target = source if role == "source" else root
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    baseline = client.post(endpoint)
    assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified", baseline.text
    before = files(root), files(source), files(data)
    paths = ["/jobs", "/production-orders", f"/jobs/{root.name}/events", f"/jobs/{source.name}/events"]
    public = {path: client.get(path).json() for path in paths}
    database = root.parent / "control_plane.sqlite3"
    held_id = "held-" + target.name
    with closing(sqlite3.connect(str(database))) as connection:
        saved = connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (target.name,)).fetchone()[0]
        assert connection.execute("SELECT 1 FROM training_runs WHERE job_id=?", (held_id,)).fetchone() is None
    held = json.loads(saved)
    held["job_id"] = held_id
    try:
        # Move only this fixture's row to a temporary key, preserving its bytes
        # for restoration. No row/file is deleted; the bound Run ID is absent.
        with closing(sqlite3.connect(str(database))) as connection, connection:
            assert connection.execute("UPDATE training_runs SET job_id=?, status_json=? WHERE job_id=? AND status_json=?",
                                      (held_id, json.dumps(held), target.name, saved)).rowcount == 1
        response = client.post(endpoint)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == ("invalid" if role == "source" else "incomplete"), report
        assert report["issues"][0]["code"] == ("FILES_NOT_VERIFIED" if role == "source" else "SEMANTICS_FAILED")
        assert report["checks"] == [] and report["source_identity"] is None
        assert not report["training_performed"] and not report["cleanup_allowed"]
        assert (files(root), files(source), files(data)) == before
        # The successful local order/status files still exist; the HTTP check
        # must neither accept them as authority nor replace the missing row.
        assert (target / "order.json").is_file() and (target / "status.json").is_file()
    finally:
        with closing(sqlite3.connect(str(database))) as connection, connection:
            assert connection.execute("UPDATE training_runs SET job_id=?, status_json=? WHERE job_id=?",
                                      (target.name, saved, held_id)).rowcount == 1
    assert client.post(endpoint).json() == baseline.json()
    assert (files(root), files(source), files(data)) == before
    assert {path: client.get(path).json() for path in paths} == public


@pytest.mark.parametrize("role", ["source", "root"])
def test_missing_order_does_not_fall_back_to_local_order(live_chain, role):
    client, root, source, data = live_chain
    target = source if role == "source" else root
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    baseline = client.post(endpoint)
    assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified", baseline.text
    before = files(root), files(source), files(data)
    paths = ["/jobs", "/production-orders", f"/jobs/{root.name}/events", f"/jobs/{source.name}/events"]
    public = {path: client.get(path).json() for path in paths}
    order_id = client.get(f"/jobs/{target.name}").json()["order_id"]
    held_id = "held-" + order_id
    database = root.parent / "control_plane.sqlite3"
    with closing(sqlite3.connect(str(database))) as connection:
        saved = connection.execute("SELECT order_json FROM production_orders WHERE order_id=?", (order_id,)).fetchone()[0]
        assert connection.execute("SELECT 1 FROM production_orders WHERE order_id=?", (held_id,)).fetchone() is None
    held = json.loads(saved)
    held["order_id"] = held_id
    try:
        # Hold the fixture order under another key. Its Run still points to
        # the absent original key; local order.json and live cache stay intact.
        with closing(sqlite3.connect(str(database))) as connection, connection:
            assert connection.execute("UPDATE production_orders SET order_id=?, order_json=? WHERE order_id=? AND order_json=?",
                                      (held_id, json.dumps(held), order_id, saved)).rowcount == 1
        response = client.post(endpoint)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == ("invalid" if role == "source" else "incomplete"), report
        assert report["issues"][0]["code"] == ("FILES_NOT_VERIFIED" if role == "source" else "SEMANTICS_FAILED")
        assert report["checks"] == [] and report["source_identity"] is None
        assert not report["training_performed"] and not report["cleanup_allowed"]
        assert (files(root), files(source), files(data)) == before
        assert (target / "order.json").is_file()
    finally:
        with closing(sqlite3.connect(str(database))) as connection, connection:
            assert connection.execute("UPDATE production_orders SET order_id=?, order_json=? WHERE order_id=?",
                                      (order_id, saved, held_id)).rowcount == 1
    assert client.post(endpoint).json() == baseline.json()
    assert (files(root), files(source), files(data)) == before
    assert {path: client.get(path).json() for path in paths} == public
