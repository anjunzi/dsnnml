"""Owned node hard exits through real CPU algorithms and public Run HTTP APIs.

Faults use the injectable process backend and OS filesystem boundary only.
The service supervisor remains alive; these are not host power-loss tests.
"""

import json
import os
from functools import partial
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner
from tests.service.test_cnn_api import _wait
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


def _hard_exit_node(context, marker, window):
    def stop(artifacts):
        evidence = {"pid": os.getpid(), "run_id": context.runtime.run_id,
                    "window": window, "artifacts": artifacts}
        with Path(marker).open("xb") as stream:
            stream.write(json.dumps(evidence).encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
        os._exit(73)

    if window == "before_compute":
        stop({})
    rename = os.rename

    def interrupted_rename(source, target, *args, **kwargs):
        if Path(target).name in {"pod_projection", "pod_identification"}:
            # Real files have been flushed; crash at the OS publication boundary.
            stop({path.name: str(path) for path in Path(source).iterdir() if path.is_file()})
        return rename(source, target, *args, **kwargs)

    if window == "before_publish":
        os.rename = interrupted_rename
    try:
        result = build_production_node_runner(context.component).run(context)
    finally:
        os.rename = rename
    # Real algorithm has published, but no success receipt reached the parent.
    assert window == "after_publish", "requested publication fault was not reached"
    stop(result.artifacts)


def _fault_registry(component, marker, window):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_hard_exit_node, marker=marker, window=window)))
    return registry


@pytest.mark.parametrize("make_order", [projection_order, identification_order], ids=["projection", "identification"])
@pytest.mark.parametrize("window", ["before_compute", "before_publish", "after_publish"])
@pytest.mark.parametrize("corrupt_basis", [False, True], ids=["unchanged", "changed-input"])
def test_node_hard_exit_preserves_failed_run_and_retry_revalidates(tmp_path, make_order, window, corrupt_basis):
    body = make_order(tmp_path)
    jobs, marker = tmp_path / "jobs", tmp_path / "hard-exit.json"
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_fault_registry, marker=str(marker), window=window),
        executor_factory=partial(NodeProcessExecutor, timeout_seconds=45)))
    runner = DefaultJobRunner(execution_backends=backends)
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        accepted = client.post("/production-orders", json=body)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        failed = _wait(client, source)
        assert failed["status"] == "failed", failed
        assert "exitcode=73" in str(failed)
        assert client.get("/jobs/" + source + "/bundle").status_code != 200
        stages = client.get("/jobs/" + source + "/stages").json()
        assert len(stages) == 1 and stages[0]["status"] == "failed", stages

    evidence = json.loads(marker.read_text(encoding="utf-8"))
    assert evidence["pid"] != os.getpid() and evidence["run_id"] == source and evidence["window"] == window
    before = {name: Path(path).read_bytes() for name, path in evidence["artifacts"].items()}
    assert bool(before) == (window != "before_compute")
    if corrupt_basis:
        basis = next(value for name, value in body["data_bindings"].items() if name.endswith(".basis"))
        ArtifactRef.from_value(basis).local_path().write_bytes(b"changed fixed basis")
    # Restart service state, then use the default (non-faulting) production runner.
    with TestClient(create_app(jobs_dir=jobs)) as client:
        accepted = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "hard-exit-retry"})
        assert accepted.status_code == 202, accepted.text
        target = accepted.json()["job_id"]
        assert target != source
        result = _wait(client, target)
        bundle = client.get("/jobs/" + target + "/bundle")
        if corrupt_basis:
            assert result["status"] == "failed", result
            assert bundle.status_code != 200
        else:
            assert result["status"] == "succeeded", result
            stages = client.get("/jobs/" + target + "/stages").json()
            assert len(stages) == 1 and stages[0]["status"] == "succeeded", stages
            assert not stages[0].get("cache_origin"), "unacknowledged artifacts must not be reused"
            assert bundle.status_code == 200 and bundle.content.startswith(b"PK")
            if window == "after_publish":
                assert bundle.content == before["bundle"]
            elif window == "before_publish":
                assert bundle.content == next(value for name, value in before.items() if name.endswith(".zip"))
            card = client.get("/jobs/" + target + "/card").json()
            assert card["job_id"] == target
            assert card["training"]["training_performed"] is (make_order is identification_order)
        assert client.post("/jobs/" + source + "/retry", json={"idempotency_key": "hard-exit-retry"}).json()["job_id"] == target
        assert client.get("/jobs/" + source).json()["status"] == "failed"
        assert client.get("/jobs/" + source + "/bundle").status_code != 200
    assert {name: Path(path).read_bytes() for name, path in evidence["artifacts"].items()} == before
