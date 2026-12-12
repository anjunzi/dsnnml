"""Ordinary CNN service exit and durable recovery through existing HTTP."""

import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.runner import DefaultJobRunner
from tests.service.ordinary_epoch_support import _epoch_registry
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_onnx_import_hard_exit import _preserved_files
from tests.service.test_onnx_service_exit import _registry
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node


def _host(root, mode, window="delivery"):
    root = Path(root)
    backends = NodeExecutionBackendRegistry()
    factory = _registry if window == "delivery" else _epoch_registry
    backends.register(NodeProcessExecutionBackend(partial(factory, root=str(root))))
    with TestClient(create_app(jobs_dir=root / "jobs", execution_mode=mode,
                              runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post("/production-orders", json=json.loads((root / "order.json").read_text()))
        assert response.status_code == 202, response.text
        (root / "accepted.json").write_text(json.dumps(response.json()))
        assert _await(lambda: (root / "exit").exists(), 60)
        os._exit(74)


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("window", ["delivery", "epoch"])
def test_service_exit_stops_ordinary_node_and_restores_committed_progress(tmp_path, mode, device, window):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("requires CUDA hardware")
    _dataset(tmp_path / "data.npz")
    order = _request(tmp_path / "data.npz")
    order["device"] = device
    order["delivery_options"] = {"onnx_simplify": False, "fmu_readiness_check": False}
    (tmp_path / "order.json").write_text(json.dumps(order))
    alive, close = lambda: False, lambda: None
    owner_alive, owner_close = lambda: False, lambda: None
    with (tmp_path / "host.log").open("wb") as log:
        host = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_ordinary_service_exit_api", str(tmp_path), mode, window],
                                stdout=log, stderr=log)
        try:
            assert _await(lambda: (tmp_path / "node.json").exists() or host.poll() is not None, 45)
            assert host.poll() is None, (tmp_path / "host.log").read_text(errors="replace")
            assert _await(lambda: (tmp_path / "accepted.json").exists(), 5)
            source = json.loads((tmp_path / "accepted.json").read_text())["job_id"]
            node = json.loads((tmp_path / "node.json").read_text())
            alive, close = _observe_node(node["pid"])
            if mode == "process":
                owner_alive, owner_close = _observe_node(node["parent"])
            (tmp_path / "exit").touch()
            assert host.wait(timeout=5) == 74
            assert _await(lambda: not alive() and not owner_alive(), 5), "ordinary execution survived service exit"
        finally:
            (tmp_path / "release-node").touch()
            (tmp_path / "exit").touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            try:
                assert _await(lambda: not alive() and not owner_alive(), 30)
            finally:
                close()
                owner_close()
    root = tmp_path / "jobs" / source
    preserved = _preserved_files(root)
    with TestClient(create_app(jobs_dir=root.parent, execution_mode=mode)) as client:
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "ordinary_recorded_processes_stopped" in preview.json()["checked"]
        request = {"idempotency_key": "ordinary-service-exit"}
        accepted = client.post(f"/jobs/{source}/retry", json=request)
        assert accepted.status_code == 202, accepted.text
        target = accepted.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        assert result["device"] == device
        assert result["summary"]["resumed_from_epoch"] == (2 if window == "delivery" else 1)
        epochs = [e["epoch"] for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
        assert epochs == ([] if window == "delivery" else [2])
        assert result["summary"]["resume_source_job_id"] == source
        assert client.post(f"/jobs/{source}/retry", json=request).json()["job_id"] == target
        assert client.get(f"/jobs/{target}/model").status_code == 200
    assert _preserved_files(root) == preserved


if __name__ == "__main__":
    _host(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "delivery")
