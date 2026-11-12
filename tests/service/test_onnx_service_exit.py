"""Service death must stop its imported-CNN node before recovery is qualified.

Only fixture-owned processes and temporary Runs are used. The child gate is
bounded and raises on release, so a failed containment check cannot train on.
"""

import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import onnx  # noqa: F401 -- native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml._paths import plain_path
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from dsnnml.training.onnx_cnn_mapping import mapped_state_digest
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_import_hard_exit import _preserved_files
from tests.service.test_onnx_import_order import order_for
from tests.service.test_onnx_initialization_store import create_registration
from tests.service.test_pod_service_exit_lifecycle import _await, _observe_node


def _gated_node(context, root):
    root = Path(root)
    original_replace = os.replace

    def replace(source, destination, *args, **kwargs):
        result = original_replace(source, destination, *args, **kwargs)
        if plain_path(destination) == context.runtime.local_workspace() / "cnn/cnn_field.pt":
            with (root / "node.pending").open("x", encoding="utf-8") as stream:
                json.dump({"pid": os.getpid(), "parent": os.getppid(), "run_id": context.runtime.run_id}, stream)
                stream.flush()
                os.fsync(stream.fileno())
            original_replace(root / "node.pending", root / "node.json")
            deadline = time.monotonic() + 25
            while not (root / "release-node").exists() and time.monotonic() < deadline:
                time.sleep(.05)
            raise RuntimeError("owned test gate released; never continue delivery after service exit")
        return result

    os.replace = replace
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = original_replace


def _registry(component, root):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_gated_node, root=root)))
    return registry


def _service(root, mode, force_containment=False):
    root = Path(root)
    retry = json.loads((root / "retry.json").read_text()) if (root / "retry.json").exists() else {}
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_registry, root=str(root)),
        executor_factory=partial(NodeProcessExecutor, timeout_seconds=60,
                                 require_parent_death_containment=force_containment)))
    with TestClient(create_app(jobs_dir=Path(retry.get("jobs", root / "jobs")), execution_mode=mode,
                              runner=DefaultJobRunner(execution_backends=backends))) as client:
        if retry.get("source"):
            response = client.post("/jobs/" + retry["source"] + "/retry", json={"idempotency_key": "service-generation"})
        else:
            response = client.post("/production-orders", json=json.loads((root / "order.json").read_text()))
        assert response.status_code == 202, response.text
        (root / "accepted.pending").write_text(json.dumps({**response.json(), "service_pid": os.getpid()}))
        os.replace(root / "accepted.pending", root / "accepted.json")
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if (root / "exit-service").exists():
                os._exit(74)
            time.sleep(.05)
        raise RuntimeError("owned test service exit gate timed out")


@pytest.fixture(scope="module")
def registration(tmp_path_factory, request):
    kind = getattr(request, "param", "identity")
    if kind != "identity":
        from tests.service.test_onnx_multigeneration import create_fixed_registration

        return create_fixed_registration(tmp_path_factory.mktemp("service-" + kind), 2, kind == "flat")
    return create_registration(tmp_path_factory.mktemp("service-import"), 2)


@pytest.mark.skipif(os.name != "nt" and not sys.platform.startswith("linux"), reason="Windows/Linux process observation")
@pytest.mark.parametrize("registration", ["identity", "grid", "flat"], indirect=True)
@pytest.mark.parametrize("mode", ["thread", "process"])
def test_service_exit_requires_stopped_owned_nodes_before_import_retry(tmp_path, registration, mode):
    _check_service_exit(tmp_path, registration, mode)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux default versus explicit containment diagnostic")
def test_explicit_node_containment_control_after_service_exit(tmp_path, registration):
    _check_service_exit(tmp_path, registration, "thread", force_containment=True)


def _check_service_exit(tmp_path, registration, mode, force_containment=False):
    jobs, order = order_for(tmp_path, registration)
    registered = registration[1]
    order["initialization_source"].update(contract=registered["artifact"]["metadata"]["contract_id"],
        normalization=registered.get("normalization", "identity_preserve_source_semantics"))
    package = jobs / ".onnx-initializations" / registered["artifact"]["artifact_id"] / "initialization.zip"
    original_package = package.read_bytes()
    (tmp_path / "order.json").write_text(json.dumps(order))
    root = Path(__file__).resolve().parents[2]
    running, close = lambda: False, lambda: None
    owner_running, owner_close = lambda: False, lambda: None
    with (tmp_path / "service.log").open("wb") as log:
        process = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_onnx_service_exit", str(tmp_path), mode,
                                    str(int(force_containment))],
            cwd=str(root), stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        try:
            assert _await(lambda: (tmp_path / "node.json").exists() or process.poll() is not None, 60)
            assert process.poll() is None, (tmp_path / "service.log").read_text(errors="replace")
            node = json.loads((tmp_path / "node.json").read_text())
            assert _await(lambda: (tmp_path / "accepted.json").exists(), 5)
            accepted = json.loads((tmp_path / "accepted.json").read_text())
            source = accepted["job_id"]
            assert node["run_id"] == source and node["pid"] not in {os.getpid(), accepted["service_pid"]}
            assert (node["parent"] == accepted["service_pid"]) is (mode == "thread")
            running, close = _observe_node(node["pid"])
            if mode == "process":
                owner_running, owner_close = _observe_node(node["parent"])
            assert running()
            (tmp_path / "exit-service").touch()
            assert process.wait(timeout=10) == 74
            stopped = _await(lambda: not running() and not owner_running(), 5)
            # Read-only preflight captures eligibility without starting a second
            # Run while the old node may still be alive.
            with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
                before = client.get("/jobs").json()
                preview = client.post("/jobs/" + source + "/retry/validate", json={"idempotency_key": "after-service-exit"})
                (tmp_path / "qualification.json").write_text(json.dumps({
                    "owned_node_stopped": stopped, "node_pid": node["pid"],
                    "source": source, "preview_status": preview.status_code, "preview": preview.json(),
                }, indent=2))
                assert client.get("/jobs").json() == before
                assert stopped, "service exited but its owned CNN process remained alive; no retry was submitted"
                assert preview.status_code == 200 and preview.json()["eligible"], preview.text
                assert "onnx_stopped_lineage" in preview.json()["checked"]
                assert "onnx_launch_authority" not in client.get("/jobs/" + source).json()
        finally:
            (tmp_path / "release-node").touch()
            (tmp_path / "exit-service").touch()
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
            node_stopped = _await(lambda: not running(), 30)
            owner_stopped = _await(lambda: not owner_running(), 30)
            close()
            owner_close()
            assert node_stopped and owner_stopped, "fixture-owned processes did not finish within their bounded gate"
    preserved = _preserved_files(jobs / source)
    assert "cnn/cnn_field.pt" in preserved
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        assert client.get("/jobs/" + source).json()["status"] == "failed"
        assert [e["epoch"] for e in client.get("/jobs/" + source + "/events").json() if e["event"] == "epoch"] == [1, 2]
        request = {"idempotency_key": "after-service-exit"}
        response = client.post("/jobs/" + source + "/retry", json=request)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        restored = _wait(client, target)
        assert restored["status"] == "succeeded", restored
        assert restored["summary"]["resumed_from_epoch"] == 2
        assert restored["summary"]["resume_source_job_id"] == source
        assert not [event for event in client.get("/jobs/" + target + "/events").json() if event["event"] == "epoch"]
        assert client.get("/jobs/" + target + "/model").status_code == 200
        assert client.get("/jobs/" + source + "/model").status_code == 409
        assert client.post("/jobs/" + source + "/retry", json=request).json()["job_id"] == target
        _assert_preserved_initialization(client, jobs, source, target, registered)
    assert _preserved_files(jobs / source) == preserved
    assert package.read_bytes() == original_package


def _assert_preserved_initialization(client, jobs, source, target, registered):
    identity = client.get("/jobs/" + target + "/card").json()["training"]["initialization"]
    assert identity["normalization"] == registered.get("normalization", "identity_preserve_source_semantics")
    before = torch.load(jobs / source / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
    after = torch.load(jobs / target / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
    assert mapped_state_digest(before["state_dict"]) == mapped_state_digest(after["state_dict"])
    if identity["normalization"] == "fixed_source_constants":
        assert identity["normalization_sha256"] == registered["normalization_sha256"]
        assert identity["loss"] == "source_normalized_output_mse"
        for checkpoint in (before, after):
            assert [checkpoint[key].tolist() for key in ("input_mean", "input_scale", "output_mean", "output_scale")] == [
                [2., -3.], [.5, 4.], [10., -20.], [2., .25]]
    if registered.get("input_layout") is not None:
        assert identity["input_layout"] == registered["input_layout"]
        assert identity["input_layout_sha256"] == registered["input_layout_sha256"]


@pytest.mark.skipif(os.name != "nt" and not sys.platform.startswith("linux"), reason="Windows/Linux process observation")
@pytest.mark.parametrize("registration", ["identity", "grid", "flat"], indirect=True)
@pytest.mark.parametrize("mode", ["thread", "process"])
def test_continuous_service_death_recovers_third_generation_without_training(tmp_path, registration, mode):
    jobs, order = order_for(tmp_path, registration)
    registered = registration[1]
    order["initialization_source"].update(contract=registered["artifact"]["metadata"]["contract_id"],
        normalization=registered.get("normalization", "identity_preserve_source_semantics"))
    package = jobs / ".onnx-initializations" / registered["artifact"]["artifact_id"] / "initialization.zip"
    original_package = package.read_bytes()
    sources, preserved = [], {}
    for generation in range(2):
        root = tmp_path / ("service-" + str(generation))
        root.mkdir()
        (root / "order.json").write_text(json.dumps(order))
        (root / "retry.json").write_text(json.dumps({"jobs": str(jobs), "source": sources[-1] if sources else None}))
        running, close = lambda: False, lambda: None
        owner_running, owner_close = lambda: False, lambda: None
        with (root / "service.log").open("wb") as log:
            process = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_onnx_service_exit",
                                        str(root), mode, "0"], cwd=str(Path(__file__).resolve().parents[2]),
                stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            try:
                assert _await(lambda: (root / "node.json").exists() or process.poll() is not None, 60)
                assert process.poll() is None, (root / "service.log").read_text(errors="replace")
                node = json.loads((root / "node.json").read_text())
                assert _await(lambda: (root / "accepted.json").exists(), 5)
                accepted = json.loads((root / "accepted.json").read_text())
                assert node["run_id"] == accepted["job_id"]
                assert node["pid"] not in {os.getpid(), accepted["service_pid"]}
                assert (node["parent"] == accepted["service_pid"]) is (mode == "thread")
                running, close = _observe_node(node["pid"])
                if mode == "process":
                    owner_running, owner_close = _observe_node(node["parent"])
                assert running() and (mode == "thread" or owner_running())
                (root / "exit-service").touch()
                assert process.wait(timeout=10) == 74
                assert _await(lambda: not running() and not owner_running(), 5)
                (root / "observation.json").write_text(json.dumps({
                    "source": accepted["job_id"], "service_exitcode": process.returncode,
                    "node_stopped": not running(), "run_owner_stopped": not owner_running(), "mode": mode,
                }))
            finally:
                (root / "release-node").touch()
                (root / "exit-service").touch()
                if process.poll() is None:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=10)
                stopped = _await(lambda: not running() and not owner_running(), 30)
                close()
                owner_close()
                assert stopped
        source = accepted["job_id"]
        with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
            failed = client.get("/jobs/" + source).json()
            assert failed["status"] == "failed" and failed["attempt"] == generation + 1
            if sources:
                assert failed["source_job_id"] == sources[-1] and failed["root_job_id"] == sources[0]
            epochs = [e["epoch"] for e in client.get("/jobs/" + source + "/events").json() if e["event"] == "epoch"]
            assert epochs == ([1, 2] if not sources else [])
            preview = client.post("/jobs/" + source + "/retry/validate", json={})
            assert preview.json()["eligible"] and "onnx_stopped_lineage" in preview.json()["checked"]
        sources.append(source)
        preserved[source] = _preserved_files(jobs / source)
        assert "cnn/cnn_field.pt" in preserved[source]
        assert {key: _preserved_files(jobs / key) for key in preserved} == preserved
        assert package.read_bytes() == original_package
    with TestClient(create_app(jobs_dir=jobs, execution_mode=mode)) as client:
        body = {"idempotency_key": "third-delivery"}
        response = client.post("/jobs/" + sources[-1] + "/retry", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        assert result["attempt"] == 3 and result["root_job_id"] == sources[0]
        assert result["summary"]["resume_source_job_id"] == sources[-1]
        assert result["summary"]["resumed_from_epoch"] == 2
        assert not [e for e in client.get("/jobs/" + target + "/events").json() if e["event"] == "epoch"]
        assert client.get("/jobs/" + target + "/model").status_code == 200
        assert client.post("/jobs/" + sources[-1] + "/retry", json=body).json()["job_id"] == target
        _assert_preserved_initialization(client, jobs, sources[-1], target, registered)
        for source in sources:
            assert client.get("/jobs/" + source + "/model").status_code == 409
            assert _preserved_files(jobs / source) == preserved[source]
    assert package.read_bytes() == original_package


if __name__ == "__main__":
    _service(sys.argv[1], sys.argv[2], bool(int(sys.argv[3])))
