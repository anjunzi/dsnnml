"""Actual synthetic service process exit with S3 inputs and durable stop authority."""

import json
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore, S3StorageProfile
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.service.s3_production_inputs import S3ProductionInputs
from tests.service.test_onnx_import_hard_exit import _preserved_files
from tests.service.test_ordinary_service_exit_api import _epoch_registry
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node
from tests.service.test_s3_production_inputs import approved_input, terminal


def _host(root):
    root = Path(root)
    raw = json.loads((root / "storage.json").read_text("utf-8"))
    for key in ("read_prefixes", "write_prefixes"):
        raw["profile"][key] = tuple(raw["profile"][key])
    with S3RemoteArtifactStore.connect(S3StorageProfile(**raw["profile"]),
            access_key="synthetic", secret_key="synthetic-not-a-secret") as store:
        source = ArtifactRef.from_value(raw["source"])
        inputs = S3ProductionInputs(S3DatasetMaterializer(root / "cache", store=store),
                                    approved_sources=[(source, raw["size"])])
        backends = NodeExecutionBackendRegistry()
        backends.register(NodeProcessExecutionBackend(partial(_epoch_registry, root=str(root))))
        with TestClient(create_app(jobs_dir=root / "jobs", s3_inputs=inputs,
                runner=DefaultJobRunner(execution_backends=backends))) as api:
            response = api.post("/production-orders", json=json.loads((root / "order.json").read_text("utf-8")))
            assert response.status_code == 202, response.text
            (root / "accepted.json").write_text(json.dumps(response.json()), encoding="utf-8")
            assert _await(lambda: (root / "exit").exists(), 60)
            os._exit(74)  # Only the owned synthetic service process.


@pytest.mark.parametrize("fault", ["valid", "permission", "stop-proof"])
def test_s3_service_exit_stops_node_and_restores_existing_progress(tmp_path, fault):
    with approved_input(tmp_path) as (request, config, fixture, _):
        request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 2
        source_ref = request["data_bindings"]["network.training_data"]
        (tmp_path / "order.json").write_text(json.dumps(request), encoding="utf-8")
        (tmp_path / "storage.json").write_text(json.dumps({
            "profile": asdict(config.materializer.store.profile), "source": source_ref,
            "size": (Path(__file__).resolve().parents[2] / "sample_data/minimal_lstm_blackbox/lstm_training_minimal.parquet").stat().st_size,
        }), encoding="utf-8")
        alive, close = lambda: False, lambda: None
        with (tmp_path / "host.log").open("wb") as log:
            host = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_s3_service_exit", str(tmp_path)],
                                    stdout=log, stderr=log)
            try:
                assert _await(lambda: (tmp_path / "node.json").exists() or host.poll() is not None, 45)
                assert host.poll() is None, (tmp_path / "host.log").read_text(errors="replace")
                assert _await(lambda: (tmp_path / "accepted.json").exists(), 5)
                source = json.loads((tmp_path / "accepted.json").read_text("utf-8"))["job_id"]
                node = json.loads((tmp_path / "node.json").read_text("utf-8"))
                alive, close = _observe_node(node["pid"])
                assert alive(), "controlled node was not alive before service exit"
                (tmp_path / "exit").touch()
                assert host.wait(timeout=5) == 74
                assert _await(lambda: not alive(), 5), "node survived its service owner"
            finally:
                try:
                    (tmp_path / "release-node").touch()
                    (tmp_path / "exit").touch()
                    if host.poll() is None:
                        host.kill()
                        host.wait(timeout=5)
                    assert _await(lambda: not alive(), 30)
                finally:
                    close()
        jobs = tmp_path / "jobs"
        preserved = _preserved_files(jobs / source)
        if fault == "permission":
            fixture.deny_prefix = "data/"
        elif fault == "stop-proof":
            with closing(sqlite3.connect(jobs / "control_plane.sqlite3")) as connection, connection:
                run = json.loads(connection.execute("SELECT status_json FROM training_runs WHERE job_id=?", (source,)).fetchone()[0])
                run.pop("ordinary_launch_authority", None)
                connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (json.dumps(run), source))
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=config)) as api:
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "s3-owner-exit"})
            if fault != "valid":
                assert response.status_code in (409, 422), response.text
                assert len(api.get("/jobs").json()["jobs"]) == 1
                assert _preserved_files(jobs / source) == preserved
                return
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
            assert result["status"] == "succeeded", result
            assert result["summary"]["resumed_from_epoch"] == 1
            assert result["summary"]["resume_source_job_id"] == source
            epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
            assert epochs == [2]
            assert api.get(f"/jobs/{target}/model").status_code == 200
        assert _preserved_files(jobs / source) == preserved


if __name__ == "__main__":
    _host(sys.argv[1])
