"""Imported CNN node exits at durable IO boundaries, observed through HTTP.

Only owned spawned nodes exit; the supervisor stays alive. No host power loss,
arbitrary ONNX support, dependency installation or production deployment.
"""

import builtins
import copy
import hashlib
import json
import os
from functools import partial
from pathlib import Path

import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path, plain_path
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_onnx_import_order import order_for
from tests.service.test_onnx_initialization_store import create_registration


def _exit_node(context, marker, window):
    workspace = context.runtime.local_workspace()
    original_replace, original_open = os.replace, builtins.open

    def stop():
        with Path(marker).open("x", encoding="utf-8") as stream:
            json.dump({"pid": os.getpid(), "run_id": context.runtime.run_id, "window": window}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os._exit(73)

    def replace(source, destination, *args, **kwargs):
        target = plain_path(destination)
        result = original_replace(source, destination, *args, **kwargs)
        if window in {"epoch1", "epoch2"} and target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            if json.loads(io_path(target).read_text(encoding="utf-8"))["completed_epoch"] == int(window[-1]):
                stop()
        if window == "partial_publish" and target == workspace / "cnn/cnn_field.pt":
            stop()
        if window == "model_publish" and target == workspace / "onnx/blackbox_step.onnx":
            stop()
        return result

    def open_file(file, mode="r", *args, **kwargs):
        if isinstance(file, (str, os.PathLike)):
            target = plain_path(file)
            if (window == "export_write" and "w" in mode and target.name == "model.onnx"
                    and target.parent.parent == workspace and target.parent.name.startswith(".cnn-delivery-")):
                stop()
        return original_open(file, mode, *args, **kwargs)

    os.replace, builtins.open = replace, open_file
    try:
        build_production_node_runner(context.component).run(context)
    finally:
        os.replace, builtins.open = original_replace, original_open
    if window == "before_receipt":
        # The actual algorithm returned and its staging cleanup finished, but
        # the spawned worker has not sent a success response to its parent.
        stop()
    raise AssertionError("requested IO failure window was not reached: " + window)


def _fault_registry(component, marker, window):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_exit_node, marker=marker, window=window)))
    return registry


def _runner(marker, window):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(
        partial(_fault_registry, marker=str(marker), window=window),
        executor_factory=partial(NodeProcessExecutor, timeout_seconds=60),
    ))
    return DefaultJobRunner(execution_backends=backends)


@pytest.fixture(scope="module")
def registration(tmp_path_factory, request):
    return create_registration(tmp_path_factory.mktemp("hard-import"), request.param)


def _preserved_files(root):
    # Retained source checkpoints and partial delivery are never rewritten by retry.
    directories = [root / "checkpoints", root / "cnn", root / "onnx", *root.glob(".cnn-delivery-*")]
    paths = [path for directory in directories if directory.is_dir()
             for path in directory.rglob("*") if path.is_file()]
    if (root / "card.json").is_file():
        paths.append(root / "card.json")
    return {path.relative_to(root).as_posix(): hashlib.sha256(io_path(path).read_bytes()).hexdigest()
            for path in paths}


def _model_state(raw):
    model = onnx.load_model_from_string(raw)
    assert model.graph.initializer, "download must contain actual learned tensors"
    return {item.name: (item.data_type, tuple(item.dims), onnx.numpy_helper.to_array(item).tobytes())
            for item in model.graph.initializer}


@pytest.mark.parametrize("registration", [1, 2, 3], indirect=True)
@pytest.mark.parametrize("window", ["epoch1", "export_write", "partial_publish", "model_publish", "before_receipt"])
def test_owned_node_exit_recovers_original_import_without_replaying_completed_epochs(tmp_path, registration, window):
    jobs, order = order_for(tmp_path, registration)
    marker = tmp_path / "exit.json"
    with TestClient(create_app(jobs_dir=jobs, runner=_runner(marker, window))) as client:
        submitted = client.post("/production-orders", json=order)
        assert submitted.status_code == 202, submitted.text
        source = submitted.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed" and "exitcode=73" in str(failed), failed
        assert client.get("/jobs/" + source + "/model").status_code == 409
    evidence = json.loads(marker.read_text(encoding="utf-8"))
    assert evidence["run_id"] == source and evidence["window"] == window
    assert type(evidence["pid"]) is int and evidence["pid"] > 0 and evidence["pid"] != os.getpid()
    preserved = _preserved_files(jobs / source)
    assert preserved and any(name.endswith("-resume.json") for name in preserved)
    assert ("cnn/cnn_field.pt" in preserved) == (window in {"partial_publish", "model_publish", "before_receipt"})
    assert ("onnx/blackbox_step.onnx" in preserved) == (window in {"model_publish", "before_receipt"})
    if window == "before_receipt":
        assert not list((jobs / source).glob(".cnn-delivery-*"))

    with TestClient(create_app(jobs_dir=jobs)) as client:
        request = {"reason": "owned node exit", "idempotency_key": "owned-exit-retry"}
        accepted = client.post("/jobs/" + source + "/retry", json=request)
        assert accepted.status_code == 202, accepted.text
        target = accepted.json()["job_id"]
        assert target != source
        restored = _wait(client, target)
        assert restored["status"] == "succeeded", restored
        completed = 1 if window == "epoch1" else 2
        assert restored["summary"]["resumed_from_epoch"] == completed
        assert restored["summary"]["resume_source_job_id"] == source
        assert restored["summary"]["initialization_policy"] == "import_onnx"
        events = client.get("/jobs/" + target + "/events")
        assert events.status_code == 200
        assert [item["epoch"] for item in events.json() if item["event"] == "epoch"] == ([2] if completed == 1 else [])
        stages = client.get("/jobs/" + target + "/stages").json()
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        model = client.get("/jobs/" + target + "/model")
        assert model.status_code == 200
        replay = client.post("/jobs/" + source + "/retry", json=request)
        assert replay.status_code == 202 and replay.json()["job_id"] == target

        baseline = copy.deepcopy(order)
        baseline["order_id"] = "continuous-hard-import"
        submitted = client.post("/production-orders", json=baseline)
        assert submitted.status_code == 202, submitted.text
        reference = submitted.json()["job_id"]
        assert _wait(client, reference)["status"] == "succeeded"
        continuous = client.get("/jobs/" + reference + "/model")
        assert continuous.status_code == 200
        assert _model_state(model.content) == _model_state(continuous.content)
        assert client.get("/jobs/" + source).json()["status"] == "failed"
        assert client.get("/jobs/" + source + "/model").status_code == 409
    assert _preserved_files(jobs / source) == preserved


@pytest.mark.parametrize("registration", [2], indirect=True)
@pytest.mark.parametrize("damage", ["initialization", "checkpoint"])
def test_hard_exit_does_not_bypass_source_integrity_or_restart_training(tmp_path, registration, damage):
    jobs, order = order_for(tmp_path, registration)
    marker = tmp_path / "exit.json"
    with TestClient(create_app(jobs_dir=jobs, runner=_runner(marker, "partial_publish"))) as client:
        accepted = client.post("/production-orders", json=order)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed" and "exitcode=73" in str(failed), failed
    if damage == "initialization":
        artifact_id = order["initialization_source"]["artifact"]["artifact_id"]
        damaged = jobs / ".onnx-initializations" / artifact_id / "initialization.zip"
    else:
        pointers = list((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        assert len(pointers) == 1
        manifest = json.loads(io_path(pointers[0]).read_text(encoding="utf-8"))
        damaged = pointers[0].parent / manifest["checkpoint_file"]
    original = io_path(damaged).read_bytes()
    # Same length, changed bytes: exercise integrity, not just a missing file.
    io_path(damaged).write_bytes(bytes([original[0] ^ 1]) + original[1:])
    preserved = _preserved_files(jobs / source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        before = client.get("/jobs").json()
        retry = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "damaged-source"})
        if damage == "initialization":
            assert retry.status_code == 422, retry.text
            assert retry.json()["error"]["code"] == "ONNX_INITIALIZATION_INVALID"
            assert client.get("/jobs").json() == before
        else:
            # Generic retry admission is not a full checkpoint qualification.
            # The real node must fail closed before any training epoch.
            assert retry.status_code == 202, retry.text
            target = retry.json()["job_id"]
            failed = _wait(client, target)
            assert failed["status"] == "failed" and "checkpoint" in failed["error"], failed
            events = client.get("/jobs/" + target + "/events")
            assert events.status_code == 200
            assert not [event for event in events.json() if event["event"] == "epoch"]
            assert client.get("/jobs/" + target + "/model").status_code == 409
        assert client.get("/jobs/" + source + "/model").status_code == 409
    assert _preserved_files(jobs / source) == preserved
    assert io_path(damaged).read_bytes() == bytes([original[0] ^ 1]) + original[1:]
