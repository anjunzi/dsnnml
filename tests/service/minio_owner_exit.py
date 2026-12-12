"""Owned synthetic service owner exit, with real read-only S3 credentials in env."""

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.s3_service_config import load_s3_config
from scripts.s3_inputs import environment_credentials
from tests.service.ordinary_epoch_support import _epoch_registry
from tests.service.owned_process_support import _await, _observe_node


def host(root, config_path, digest):
    backend = NodeExecutionBackendRegistry()
    backend.register(NodeProcessExecutionBackend(partial(_epoch_registry, root=str(root))))
    config = load_s3_config(config_path, sha256=digest)
    with config.open_inputs(**environment_credentials()) as inputs, TestClient(create_app(
        jobs_dir=root / "jobs", s3_inputs=inputs, runner=DefaultJobRunner(execution_backends=backend)
    )) as api:
        response = api.post("/production-orders", json=json.loads((root / "order.json").read_text("utf-8")))
        assert response.status_code == 202, "synthetic S3 owner root refused"
        (root / "accepted.json").write_text(json.dumps(response.json()), encoding="utf-8")
        assert _await(lambda: (root / "exit").exists(), 60)
        os._exit(74)  # Only the explicitly spawned synthetic service process.


def failed_source(root, config_path, digest, request, *, credentials):
    (root / "order.json").write_text(json.dumps(request), encoding="utf-8")
    environment = {**os.environ, "DSNNML_S3_ACCESS_KEY": credentials["access_key"],
                   "DSNNML_S3_SECRET_KEY": credentials["secret_key"]}
    environment.pop("DSNNML_S3_SESSION_TOKEN", None)
    if credentials.get("session_token"):
        environment["DSNNML_S3_SESSION_TOKEN"] = credentials["session_token"]
    alive, close = lambda: False, lambda: None
    log_path = root / "owner.log"
    with log_path.open("xb") as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.minio_owner_exit",
                                    str(root), str(config_path), digest],
                                   env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            assert _await(lambda: (root / "node.json").exists() or process.poll() is not None, 45)
            assert process.poll() is None, "synthetic owner exited before the checkpoint gate"
            assert _await(lambda: (root / "accepted.json").exists(), 5)
            node = json.loads((root / "node.json").read_text("utf-8"))
            alive, close = _observe_node(node["pid"])
            assert alive(), "recorded training node was not alive before owner exit"
            (root / "exit").touch()
            assert process.wait(timeout=5) == 74
            assert _await(lambda: not alive(), 5), "node survived its recorded owner"
        finally:
            (root / "release-node").touch()
            (root / "exit").touch()
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            try:
                assert _await(lambda: not alive(), 30)
            finally:
                close()
    content = log_path.read_bytes()
    assert all(value.encode() not in content for value in credentials.values() if value)
    return json.loads((root / "accepted.json").read_text("utf-8"))["job_id"]


if __name__ == "__main__":
    host(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
