"""Source payload integrity through the approved read-only semantic HTTP seam."""

import copy
import hashlib
import io
import json
import sqlite3
import subprocess
from contextlib import closing

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_training import OPTIONS


@pytest.fixture(scope="module")
def completed_chain(trained_source, tmp_path_factory):
    data = tmp_path_factory.mktemp("semantic-source-data")
    validation = body(data)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=validation)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        graph = recipe(trained_source.name, preview.json()["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = {**copy.deepcopy(OPTIONS), "epochs": 1}
        submitted = client.post("/production-orders", json={
            "name": "source payload semantic acceptance", "device": "cpu", "recipe_snapshot": graph,
            "requested_delivery_format": "onnx", "data_bindings": {"cnn.training_data": validation["artifact"]},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
    return trained_source.parent / job, data


@pytest.mark.parametrize("corruption", ["mean", "head_nan"])
def test_changed_source_payload_cannot_be_qualified_by_refreshed_file_hashes(trained_source, completed_chain, corruption):
    root, data = completed_chain
    endpoint = f"/jobs/{root.name}/cnn-temporal-semantics/validate"
    with TestClient(create_app(jobs_dir=root.parent)) as client:
        baseline = client.post(endpoint)
        assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified", baseline.text
        paths = ["/jobs", "/production-orders", f"/jobs/{root.name}/events", f"/jobs/{root.name}/card",
                 f"/jobs/{trained_source.name}/events", f"/jobs/{trained_source.name}/card"]
        public = {path: client.get(path).json() for path in paths}
        before = files(root), files(trained_source), files(data)
        checkpoint = trained_source / "cnn/cnn_field.pt"
        checkpoint_raw = checkpoint.read_bytes()
        stage_path = next((trained_source / "stages").glob("*.json"))
        stage_raw = stage_path.read_bytes()
        payload = torch.load(io.BytesIO(checkpoint_raw), weights_only=True, map_location="cpu")
        if corruption == "mean":
            # Still finite and structurally valid, but no longer the pinned source.
            payload["input_mean"].add_(1)
        else:
            # Even the regression head, unused by frozen feature extraction,
            # remains part of the owned source's checked model payload.
            head = next(value for key, value in payload["state_dict"].items() if key.startswith("head."))
            head.fill_(float("nan"))
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        damaged = buffer.getvalue()
        stage = json.loads(stage_raw)
        stage["artifact_integrity"]["checkpoint"].update(
            sha256=hashlib.sha256(damaged).hexdigest(), size_bytes=len(damaged))
        try:
            checkpoint.write_bytes(damaged)
            stage_path.write_text(json.dumps(stage), encoding="utf-8")
            changed = files(root), files(trained_source), files(data)
            observed = client.post(f"/jobs/{root.name}/cnn-temporal-artifacts/validate")
            assert observed.status_code == 200 and observed.json()["status"] == "files_verified", observed.text
            response = client.post(endpoint)
            assert response.status_code == 200, response.text
            report = response.json()
            assert report["status"] == "invalid", report
            assert report["issues"][0]["code"] == "SEMANTICS_INVALID"
            assert report["checks"] == [] and report["source_identity"] is None
            assert not any(report[key] for key in (
                "training_performed", "feature_values_recomputed", "cleanup_allowed", "references_checked"))
            assert str(trained_source) not in response.text
            assert (files(root), files(trained_source), files(data)) == changed
            assert {path: client.get(path).json() for path in paths} == public
        finally:
            # Only this module's newly trained synthetic source is faulted.
            checkpoint.write_bytes(checkpoint_raw)
            stage_path.write_bytes(stage_raw)
        assert client.post(endpoint).json() == baseline.json()
        assert (files(root), files(trained_source), files(data)) == before
        assert {path: client.get(path).json() for path in paths} == public


@pytest.mark.parametrize("timing", ["after", "before", "during_entry"])
def test_committed_run_change_cannot_use_cached_success(trained_source, tmp_path, monkeypatch, timing):
    validation = body(tmp_path)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        preview = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=validation)
        assert preview.status_code == 200 and preview.json()["valid"], preview.text
        graph = recipe(trained_source.name, preview.json()["report"]["source"]["source_identity"], validation["parameters"])
        graph["nodes"][1]["parameters"] = {**copy.deepcopy(OPTIONS), "epochs": 1}
        submitted = client.post("/production-orders", json={
            "name": "live semantic authority acceptance", "device": "cpu", "recipe_snapshot": graph,
            "requested_delivery_format": "onnx", "data_bindings": {"cnn.training_data": validation["artifact"]},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}})
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "succeeded"
        # Keep the same service instance that executed this Run: its live
        # cache must not replace committed authority at the final observation.
        root = trained_source.parent / job
        endpoint = f"/jobs/{job}/cnn-temporal-semantics/validate"
        baseline = client.post(endpoint)
        assert baseline.status_code == 200 and baseline.json()["status"] == "semantics_verified", baseline.text
        before = files(root), files(trained_source), files(tmp_path)
        database = root.parent / "control_plane.sqlite3"
        with closing(sqlite3.connect(str(database))) as connection:
            saved = connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (job,)).fetchone()[0]
        altered = json.loads(saved)
        altered["error"] = "owned test authority changed after child observation"
        if timing == "before":
            altered["status"] = "failed"
        raw = json.dumps(altered)
        original_popen = subprocess.Popen
        original_connect = sqlite3.connect
        changed = []
        readonly_connections = []
        def commit_change():
            with closing(sqlite3.connect(str(database))) as connection, connection:
                assert connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=? AND status_json=?",
                                          (raw, job, saved)).rowcount == 1
            changed.append(job)
        def after_initial_read(*args, **kwargs):
            if "mode=ro" in str(args[0]):
                readonly_connections.append(args[0])
                if len(readonly_connections) == 2:
                    commit_change()
            return original_connect(*args, **kwargs)
        def after_child(args, **kwargs):
            child = original_popen(args, **kwargs)
            if "dsnnml.service.cnn_temporal_semantics_process" in args:
                communicate = child.communicate
                def committed_change(*a, **k):
                    observed = communicate(*a, **k)
                    # External storage fault, committed after the real child
                    # returns; no manager/reader/stop-proof mocks or fake Run.
                    commit_change()
                    return observed
                child.communicate = committed_change
            return child
        try:
            with monkeypatch.context() as fault:
                if timing == "before":
                    commit_change()
                elif timing == "during_entry":
                    fault.setattr(sqlite3, "connect", after_initial_read)
                else:
                    fault.setattr(subprocess, "Popen", after_child)
                response = client.post(endpoint)
            assert changed == [job]
            assert response.status_code == 200, response.text
            assert response.json()["status"] == ("not_checked" if timing == "before" else "invalid"), response.text
            assert response.json()["issues"][0]["code"] == ("RUN_NOT_SUCCEEDED" if timing == "before" else "SEMANTICS_CHANGED")
            assert response.json()["checks"] == []
            assert not response.json()["training_performed"] and not response.json()["cleanup_allowed"]
            assert (files(root), files(trained_source), files(tmp_path)) == before
        finally:
            with closing(sqlite3.connect(str(database))) as connection, connection:
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (saved, job))
        assert client.post(endpoint).json() == baseline.json()
        assert (files(root), files(trained_source), files(tmp_path)) == before
