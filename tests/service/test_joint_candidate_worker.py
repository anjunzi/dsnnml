"""Production node registry/spawn acceptance, not public candidate admission."""

import json
from copy import deepcopy

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.node_worker import NodeProcessExecutor, NodeWorkerError
from dsnnml.service.runner import build_production_node_runner_registry
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_joint_candidate_execution import context, progress, setup
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.training.test_joint_candidate import same_state


def request(ctx):
    return NodeExecutionRequest(request_id=ctx.runtime.run_id + ":joint", envelope=ctx.envelope, runtime=ctx.runtime)


def backend():
    return NodeProcessExecutionBackend(build_production_node_runner_registry,
        executor_factory=lambda: NodeProcessExecutor(timeout_seconds=60))


@pytest.mark.parametrize("fault", ["no_runtime_candidate", "no_incremental", "ordinary_id", "fmu", "bundle", "cuda"])
def test_registry_rejects_ambiguous_candidates_before_parent_io(tmp_path, joint_case, monkeypatch, fault):  # noqa: F811
    from dataclasses import replace

    import dsnnml.service.joint_candidate_execution as candidate
    import dsnnml.training.joint_temporal as ordinary

    _, recipe, ref = setup(tmp_path, joint_case[2])
    ctx = context(tmp_path / "candidate", recipe, ref)
    if fault == "no_runtime_candidate":
        del ctx.runtime.metadata["joint_candidate"]
    elif fault == "no_incremental":
        del ctx.envelope.parameters["incremental"]
    elif fault == "ordinary_id":
        ctx.runtime.metadata["joint_training_id"] = "ordinary-order"
    elif fault in {"fmu", "bundle"}:
        ctx.runtime.metadata["requested_delivery_format"] = fault
    else:
        ctx.runtime = replace(ctx.runtime, device="cuda:0")
    monkeypatch.setattr(candidate, "read_joint_parent", lambda *a, **k: pytest.fail("parent IO before runtime validation"))
    monkeypatch.setattr(ordinary, "fit_joint_temporal", lambda *a, **k: pytest.fail("candidate fell back to ordinary training"))
    with pytest.raises(NodeExecutionError) as failure:
        build_production_node_runner_registry("JointTemporalField").execute_request(request(ctx))
    assert isinstance(failure.value.cause, ValueError)
    assert not (tmp_path / "candidate/checkpoints").exists()
    assert not (tmp_path / "candidate/card.json").exists()


def test_spawn_delivery_failure_and_direct_retry_chain(tmp_path, joint_case):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    before = file_bytes(parent)
    registry = build_production_node_runner_registry("JointTemporalField")
    baseline = registry.execute_request(request(context(tmp_path / "baseline", recipe, ref)))
    expected = torch.load(baseline.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    worker = backend()
    # A real filesystem publication failure occurs after both epochs, inside the
    # unmodified spawned handler. No monkeypatch or custom training worker.
    for run, source_id in (("first", ""), ("second", "first")):
        ctx = context(tmp_path / run, recipe, ref, source_id=source_id)
        (tmp_path / run / "onnx/blackbox_step.onnx").mkdir(parents=True)
        stages = StageManifestStore(tmp_path / run / "stages")
        with pytest.raises(NodeExecutionError, match="PermissionError|IsADirectoryError") as failure:
            worker.execute(request(ctx), observer=stages)
        assert isinstance(failure.value.cause, NodeWorkerError)
        payload = progress(tmp_path / run)[3]
        assert payload["owner_run_id"] == run and payload["completed_epoch"] == 2
        assert not (tmp_path / run / "card.json").exists()
        assert stages.list()[0]["status"] == "failed"
    ctx = context(tmp_path / "third", recipe, ref, source_id="second")
    stages = StageManifestStore(tmp_path / "third/stages")
    actual = worker.execute(request(ctx), observer=stages)
    summary = actual.outputs["summary"]
    assert summary["resumed_from_epoch"] == 2 and summary["resume_source_job_id"] == "second"
    snapshot = torch.load(actual.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    same_state(expected["state_dict"], snapshot["state_dict"])
    assert expected["history"] == snapshot["history"]
    assert expected["pod_report"] == snapshot["pod_report"]
    assert progress(tmp_path / "third")[3]["owner_run_id"] == "third"
    assert actual.output_artifacts["predictions"].metadata["candidate_id"] == "candidate-a"
    assert actual.output_artifacts["predictions"].metadata["incremental"]["auto_publish"] is False
    card = json.loads((tmp_path / "third/card.json").read_text(encoding="utf-8"))
    assert card["training"]["resumed_from_epoch"] == 2
    assert stages.list()[0]["status"] == "succeeded"
    assert before == file_bytes(parent)


@pytest.mark.parametrize("fault", ["missing_direct_source", "foreign_order", "damaged_progress"])
def test_spawn_invalid_retry_fails_without_restarting(tmp_path, joint_case, fault):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    first = context(tmp_path / "first", recipe, ref)
    build_production_node_runner_registry("JointTemporalField").execute_request(request(first))
    before = file_bytes(parent)
    if fault == "missing_direct_source":
        # An available ancestor may not rescue the explicitly selected source.
        (tmp_path / "direct").mkdir()
        (tmp_path / "direct/order.json").write_text(json.dumps({"retry_of_job_id": "first"}), encoding="utf-8")
    elif fault == "damaged_progress":
        progress(tmp_path / "first")[2].write_bytes(b"damaged progress")
    ctx = context(tmp_path / "retry", recipe, ref,
        source_id="direct" if fault == "missing_direct_source" else "first",
        candidate_id="other-order" if fault == "foreign_order" else "candidate-a")
    expected = "binding" if fault == "foreign_order" else "integrity"
    with pytest.raises(NodeExecutionError, match=expected) as failure:
        backend().execute(request(ctx))
    assert isinstance(failure.value.cause, NodeWorkerError)
    assert not (tmp_path / "retry/card.json").exists()
    assert not list((tmp_path / "retry/checkpoints").rglob("*.pt"))
    assert before == file_bytes(parent)


def test_canceled_request_never_starts_candidate(tmp_path, joint_case):  # noqa: F811
    parent, recipe, ref = setup(tmp_path, joint_case[2])
    before = file_bytes(parent)
    ctx = context(tmp_path / "canceled", recipe, ref)
    token = CancellationToken()
    token.request("controlled cancellation")
    with pytest.raises(CancellationRequested):
        backend().execute(request(ctx), cancellation_token=token)
    assert not (tmp_path / "canceled/checkpoints").exists()
    assert not (tmp_path / "canceled/card.json").exists()
    assert before == file_bytes(parent)


def test_candidate_graph_and_order_still_fail_closed(tmp_path, joint_case):  # noqa: F811
    _, recipe, ref = setup(tmp_path, joint_case[2])
    body = {"name": "not admitted", "device": "cpu", "recipe_snapshot": deepcopy(recipe),
        "data_bindings": {"joint.training_data": ref.to_dict()}}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = client.post("/model-graphs/validate", json={"graph": recipe})
        assert report.status_code == 200, report.text
        assert report.json()["production_ready"] is False
        assert client.post("/production-orders", json=body).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
