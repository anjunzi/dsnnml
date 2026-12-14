"""HTTP recovery after death of a real service owning combination workers.

Use the production runner unchanged and a bounded filesystem gate.
No checkpoint/launch/stop evidence is synthesized and retry uses the normal
production runner. Only processes created by this test are stopped.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_onnx_import_hard_exit import _preserved_files
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node


def _host(root, jobs, mode, epoch):
    root = Path(root)
    with TestClient(create_app(jobs_dir=Path(jobs), execution_mode=mode)) as client:
        endpoint = (root / "endpoint.txt").read_text() if (root / "endpoint.txt").exists() else "/production-orders"
        response = client.post(endpoint, json=json.loads((root / "order.json").read_text()))
        assert response.status_code == 202, response.text
        (root / "accepted.pending").write_text(json.dumps(response.json()))
        os.replace(root / "accepted.pending", root / "accepted.json")
        assert _await(lambda: (root / "exit").exists(), 60)
        os._exit(74)


def _interrupt(root, jobs, body, mode, epoch, *, batches=0, endpoint="/production-orders", before_exit=None):
    root.mkdir(parents=True, exist_ok=True)
    (root / "order.json").write_text(json.dumps(body))
    (root / "endpoint.txt").write_text(endpoint)
    alive, close = lambda: False, lambda: None
    owner_alive, owner_close = lambda: False, lambda: None
    env = dict(os.environ)
    env["DSNNML_TEST_EXIT_GATE_ROOT"] = str(root)
    env["DSNNML_TEST_EXIT_GATE_JOBS"] = str(jobs)
    env["DSNNML_TEST_EXIT_GATE_EPOCH"] = str(epoch)
    env["DSNNML_TEST_EXIT_GATE_BATCHES"] = str(batches)
    gate = Path(__file__).parent / "combination_exit_site"
    env["PYTHONPATH"] = str(gate) + os.pathsep + env.get("PYTHONPATH", "")
    with (root / "host.log").open("wb") as log:
        host = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_combination_service_exit", str(root), str(jobs), mode, str(epoch)],
                                stdout=log, stderr=log, env=env)
        try:
            assert _await(lambda: (root / "node.json").exists() or host.poll() is not None, 45)
            assert host.poll() is None, (root / "host.log").read_text(errors="replace")
            assert (root / "node.json").exists(), (root / "host.log").read_text(errors="replace")
            assert _await(lambda: (root / "accepted.json").exists(), 5)
            source = json.loads((root / "accepted.json").read_text())["job_id"]
            node = json.loads((root / "node.json").read_text())
            assert node["run_id"] == source
            alive, close = _observe_node(node["pid"])
            if mode == "process":
                owner_alive, owner_close = _observe_node(node["parent"])
            assert alive(), "fixture node must still be executing before service exit"
            if before_exit is not None:
                before_exit(node)
            if mode == "process":
                assert owner_alive(), "fixture Run owner must still be executing before service exit"
            (root / "exit").touch()
            assert host.wait(timeout=5) == 74
            assert _await(lambda: not alive() and not owner_alive(), 5), "combination worker survived service exit"
        finally:
            (root / "release-node").touch()
            (root / "exit").touch()
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
            try:
                assert _await(lambda: not alive() and not owner_alive(), 30)
            finally:
                close()
                owner_close()
    return source


def _source_artifacts(root):
    preserved = _preserved_files(root)
    for path in root.glob("cnn_temporal*"):
        paths = path.rglob("*") if path.is_dir() else [path]
        for entry in paths:
            if entry.is_file():
                preserved[entry.relative_to(root).as_posix()] = hashlib.sha256(entry.read_bytes()).hexdigest()
    return preserved


def _recover(jobs, source, mode, epoch, *, temporal=False, batches=0):
    root = jobs / source
    preserved = _source_artifacts(root)
    assert preserved, "interrupted source must retain real checkpoint files"
    with TestClient(create_app(jobs_dir=root.parent, execution_mode=mode)) as client:
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "ordinary_recorded_processes_stopped" in preview.json()["checked"]
        request = {"idempotency_key": "combination-service-exit"}
        accepted = client.post(f"/jobs/{source}/retry", json=request)
        assert accepted.status_code == 202, accepted.text
        target = accepted.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_epoch"] == epoch
        if temporal:
            assert result["summary"]["resumed_from_batch"] == batches
        assert result["summary"]["resume_source_job_id"] == source
        epochs = [e["epoch"] for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
        assert epochs == list(range(epoch + 1, 3))
        assert client.post(f"/jobs/{source}/retry", json=request).json()["job_id"] == target
        assert client.get(f"/jobs/{target}/model").status_code == 200
        if temporal:
            inspected = client.post(f"/jobs/{target}/cnn-temporal-artifacts/validate")
            assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
    assert _source_artifacts(root) == preserved
    return target


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("epoch", [1, 2], ids=["epoch", "completed"])
def test_temporal_service_exit_recovers_exact_progress(tmp_path, trained_source, request_body, mode, epoch):
    request_body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 2
    encoder_before = files(trained_source)
    source = _interrupt(tmp_path, trained_source.parent, request_body, mode, epoch)
    _recover(trained_source.parent, source, mode, epoch, temporal=True)
    assert files(trained_source) == encoder_before


@pytest.mark.parametrize("mode", ["thread", "process"])
@pytest.mark.parametrize("epoch", [1, 2], ids=["epoch", "completed"])
def test_field_service_exit_recovers_exact_progress(tmp_path, mode, epoch):
    from dsnnml.domain.artifacts import ArtifactRef
    from tests.service.test_field_surrogate_cancellation import _dataset

    data = _dataset(tmp_path / "fields.npz")
    recipe_file = Path(__file__).resolve().parents[2] / "configs/recipes/field_surrogate_pod_lstm_rbf.yaml"
    recipe = yaml.safe_load(recipe_file.read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"].update(n_modes=2, hidden_dims=[4], seq_len=2,
                                          epochs=2, batch_size=8, dropout=0.)
    body = {"name": "Field CPU service exit", "device": "cpu", "recipe_snapshot": recipe,
            "requested_delivery_format": "onnx", "data_bindings": {
                "surrogate.training_data": ArtifactRef.from_local_file("fields", data, format="npz").to_dict()},
            "delivery_options": {"onnx_simplify": False, "fmu_readiness_check": False}}
    jobs = tmp_path / "jobs"
    source = _interrupt(tmp_path, jobs, body, mode, epoch)
    _recover(jobs, source, mode, epoch)


if __name__ == "__main__":
    _host(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))
