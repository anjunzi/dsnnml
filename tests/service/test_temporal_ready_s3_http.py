"""Retained POD and failed import recover through the existing HTTP contract."""

import json
import shutil
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

from fastapi.testclient import TestClient

from dsnnml._paths import plain_path
from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_s3_temporal_inputs import approved_temporal


def test_ready_pod_and_partial_import_retry_keep_sources_and_train_only_once(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    with approved_temporal(tmp_path) as (request, _, inputs, _):
        cached = snapshot(tmp_path / "cache")
        original_resolve, stopped = Path.resolve, []

        def resolved(path, *args, **kwargs):
            # Only this new workspace: fail at the filesystem boundary after
            # the original POD child has committed its stage and stopped.
            if path.parent == jobs and not stopped:
                for pointer in (path / "stages").glob("*.json"):
                    stage = json.loads(pointer.read_text("utf-8"))
                    if stage["component"] == "PODReducer" and stage["status"] == "succeeded":
                        stopped.append(path)
                        raise OSError("synthetic HTTP failure after POD commit")
            return original_resolve(path, *args, **kwargs)

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            preflight = api.post("/production-orders/validate", json=request)
            assert preflight.status_code == 200 and preflight.json()["submission_ready"], preflight.text
            with monkeypatch.context() as patch:
                patch.setattr(Path, "resolve", resolved)
                response = api.post("/production-orders", json=request)
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
                result = terminal(api, source)
            assert result["status"] == "failed" and "after POD commit" in result["error"], result
            assert stopped == [jobs / source]
            assert not [e for e in api.get(f"/jobs/{source}/events").json() if e["event"] == "epoch"]
            stages = api.get(f"/jobs/{source}/stages").json()
            assert len(stages) == 1 and stages[0]["component"] == "PODReducer"
        original_source = snapshot(jobs / source)
        original_copy, interrupted = shutil.copyfile, []

        def copied(source_path, destination, *args, **kwargs):
            path = plain_path(Path(destination))
            if path.parent.parent.name == "restored" and path.parents[3] == jobs:
                assert not interrupted
                with Path(source_path).open("rb") as stream:
                    partial = stream.read(64)
                assert len(partial) == 64
                path.write_bytes(partial)
                interrupted.append(path)
                raise OSError("synthetic HTTP partial POD copy")
            return original_copy(source_path, destination, *args, **kwargs)

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            with monkeypatch.context() as patch:
                patch.setattr(shutil, "copyfile", copied)
                response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "partial-import"})
                assert response.status_code == 202, response.text
                middle = response.json()["job_id"]
                result = terminal(api, middle)
            assert result["status"] == "failed" and "partial POD copy" in result["error"], result
            assert len(interrupted) == 1 and interrupted[0].stat().st_size == 64
            assert not [e for e in api.get(f"/jobs/{middle}/events").json() if e["event"] == "epoch"]
        retained_middle = snapshot(jobs / middle)
        assert snapshot(jobs / source) == original_source

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            body = {"idempotency_key": "recover-retained-pod"}
            response = api.post(f"/jobs/{middle}/retry", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            assert result["source_job_id"] == middle and result["root_job_id"] == source
            assert result["attempt"] == 3
            assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json()
                    if e["event"] == "epoch"] == [1]
            model = api.get(f"/jobs/{target}/model")
            assert model.status_code == 200, model.text
            onnx.checker.check_model(model.content)
            assert api.post(f"/jobs/{middle}/retry", json=body).json()["job_id"] == target
            assert len(api.get("/jobs").json()["jobs"]) == 3
            assert len(api.get("/production-orders").json()["orders"]) == 1
        assert snapshot(jobs / source) == original_source
        assert snapshot(jobs / middle) == retained_middle
        assert snapshot(tmp_path / "cache") == cached
