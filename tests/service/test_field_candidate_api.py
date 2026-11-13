"""Tiny real CPU public candidates; no simulated success/parent stage publication."""

import copy
import hashlib
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.field_candidate_runtime import field_order_identity
from dsnnml.service.field_surrogate_execution import execute_field_surrogate
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.parent_snapshot import _stage_snapshot_location
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_field_candidate_runtime import produced  # noqa: F401
from tests.service.test_service_e2e import _wait_terminal as _wait_status


def _wait_terminal(client, job_id, timeout=180.0):
    result = _wait_status(client, job_id, timeout=timeout)
    if result["status"] == "succeeded":
        # Success is durable before deferred checkpoint maintenance. Wait only
        # for this owned Run before asserting cleanup or capturing all files.
        manager = client.app.state.manager
        with manager._lock:
            future = manager._futures.get(job_id)
        if future is not None:
            future.result(timeout=10)
    return result


def files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def body(artifact):
    return {"artifact": artifact, "reason": "最小 CPU 候选验收", "device": "cpu", "epochs": 2,
            "batch_size": 8, "seed": 7, "lr": .001,
            "assessment": {"retention_data": artifact, "adaptation_data": artifact}}


def snapshot(root):
    path, _, _ = _stage_snapshot_location(root, "FieldSurrogate", "checkpoint")
    return torch.load(path, weights_only=True, map_location="cpu")


def submit(client, parent, request):
    response = client.post("/jobs/" + parent + "/candidates", json=request)
    assert response.status_code == 202, response.text
    ref = response.json()
    info = _wait_terminal(client, ref["job_id"])
    return ref, info


def _failed_field_node(context, point_file):
    point = Path(point_file).read_text(encoding="utf-8")

    class Fault:
        def raise_if_requested(self, safe_point=""):
            context.cancellation_token.raise_if_requested(safe_point)
            if safe_point == point:
                raise RuntimeError("injected field failure at " + point)

    return execute_field_surrogate(replace(context, cancellation_token=Fault()))


def _failed_field_registry(component, point_file):
    assert component == "FieldSurrogate"
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_failed_field_node, point_file=point_file)))
    return registry


def _failed_field_runner(point_file):
    # The real backend owns launch, wait and durable stop evidence. The
    # injected safe-point exception never writes or substitutes credentials.
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_failed_field_registry, point_file=str(point_file))))
    return DefaultJobRunner(execution_backends=backends)


def test_public_two_generations_cards_events_and_download(produced, tmp_path):  # noqa: F811
    _, _, artifact, parent = produced
    before = files(parent)
    with TestClient(create_app(jobs_dir=parent.parent, max_workers=1)) as client:
        request = body(artifact)
        request["idempotency_key"] = "field-public-generation-one"
        ref, info = submit(client, parent.name, request)
        assert info["status"] == "succeeded", info.get("error")
        first = parent.parent / ref["job_id"]
        assert client.post("/jobs/" + parent.name + "/candidates", json=request).json()["job_id"] == first.name
        card_response = client.get("/jobs/" + first.name + "/card")
        assert card_response.status_code == 200, card_response.text
        card = card_response.json()
        assert card["training"]["candidate_id"] == ref["order_id"]
        assert card["training"]["resumed_from_epoch"] == 0
        assert card["evaluation"]["window_count"] == 5
        assert card["evaluation"]["window_timestep_count"] == 10
        assert card["evaluation"]["per_variable"]["field_0"]["rmse"] >= 0
        assert card["assessment"]["status"] == "review_required"
        assert not card["production_approved"] and not card["auto_publish"]
        assert client.get("/jobs/" + first.name + "/model").status_code == 200
        events = [json.loads(line) for line in (first / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [e["epoch"] for e in events if e["event"] == "epoch"] == [1, 2]
        assert any(e["event"] == "run_end" for e in events)
        assert not list((first / "checkpoints/field_candidate_in_progress").glob("*-resume.json"))
        one = snapshot(first)
        _, _, manifest = _stage_snapshot_location(first, "FieldSurrogate", "checkpoint")
        order = json.loads((first / "order.json").read_text(encoding="utf-8"))
        assert manifest["execution_fingerprint"] == field_order_identity(order)[1]
        assert manifest["execution_runtime"]["executor"] == "node_process"
        previous = files(first)
        with np.load(artifact["uri"]) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["coarse_fields"][:28] += .1
        data = tmp_path / "generation-two.npz"
        np.savez(data, **arrays)
        second_artifact = copy.deepcopy(artifact)
        second_artifact.update(uri=str(data), checksum="sha256:" + hashlib.sha256(data.read_bytes()).hexdigest())
        second_artifact["metadata"]["dataset_version"] = "v3-public"
        preview = client.post("/jobs/" + first.name + "/candidates/validate", json=body(second_artifact))
        assert preview.json()["eligible"], preview.text
        ref2, info2 = submit(client, first.name, body(second_artifact))
        assert info2["status"] == "succeeded", info2.get("error")
        two = snapshot(parent.parent / ref2["job_id"])
        assert one["root_fit"] == two["root_fit"]
        assert one["frozen_identity"] == two["frozen_identity"]
        assert one["context"]["parent_identity"] != two["context"]["parent_identity"]
        assert previous == files(first)
    assert before == files(parent)


def test_public_retries_keep_direct_epochs_until_task_success(produced, tmp_path):  # noqa: F811
    _, _, artifact, parent = produced
    before = files(parent)
    point_file = tmp_path / "field-fault.txt"
    point_file.write_text("field_candidate_after_epoch_save", encoding="utf-8")
    with TestClient(create_app(jobs_dir=parent.parent, runner=_failed_field_runner(point_file))) as client:
        first, info = submit(client, parent.name, body(artifact))
        assert info["status"] == "failed" and "injected field failure" in info["error"], info
        source = parent.parent / first["job_id"]
        assert list((source / "checkpoints/field_candidate_in_progress").glob("*-resume.json"))
        check = client.get("/jobs/" + source.name + "/checkpoint-validation")
        assert check.status_code == 200, check.text
        assert check.json()["status"] == "files_verified", check.text
        saved = files(source)
        point_file.write_text("field_candidate_export", encoding="utf-8")
        response = client.post("/jobs/" + source.name + "/retry", json={"reason": "recover first epoch"})
        assert response.status_code == 202, response.text
        second = response.json()["job_id"]
        info2 = _wait_terminal(client, second)
        assert info2["status"] == "failed" and "field_candidate_export" in info2["error"], info2
        assert saved == files(source)
        second_root = parent.parent / second
        events = [json.loads(line) for line in (second_root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert next(e for e in events if e["event"] == "run_start")["resumed_from_epoch"] == 1
        assert [e["epoch"] for e in events if e["event"] == "epoch"] == [2]
        saved2 = files(second_root)
    # Final retry uses the real spawned node worker, including service restart.
    with TestClient(create_app(jobs_dir=parent.parent, max_workers=1)) as client:
        response = client.post("/jobs/" + second + "/retry", json={"reason": "redeliver completed training"})
        assert response.status_code == 202, response.text
        final = parent.parent / response.json()["job_id"]
        info3 = _wait_terminal(client, final.name)
        assert info3["status"] == "succeeded", info3.get("error")
        assert info3["order_id"] == first["order_id"]
        assert info3["summary"]["resumed_from_epoch"] == 2
        assert info3["summary"]["resume_source_job_id"] == second
        events = [json.loads(line) for line in (final / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert not [e for e in events if e["event"] == "epoch"]
        assert not list((final / "checkpoints/field_candidate_in_progress").glob("*-resume.json"))
        assert saved2 == files(second_root) and saved == files(source)
        assert client.get("/jobs/" + final.name + "/candidate-parent-validation").json()["eligible"]
        # A separate uninterrupted CPU fit with this exact candidate identity.
        from dsnnml.service.field_candidate_execution import execute_field_candidate

        order = json.loads((final / "order.json").read_text(encoding="utf-8"))
        _, fingerprint, candidate_id = field_order_identity(order)
        reference = execute_field_candidate(parent.parent / ("reference-" + final.name), order["recipe_snapshot"], artifact,
            candidate_id=candidate_id, node_id="surrogate", execution_fingerprint=fingerprint)
        expected = torch.load(reference["checkpoint"], weights_only=True, map_location="cpu")
        actual = snapshot(final)
        assert actual["history"] == expected["history"]
        for name, value in actual["state_dict"].items():
            assert torch.equal(value, expected["state_dict"][name]), name
    assert files(parent) == before


def test_public_retry_waits_for_owned_post_success_cleanup(produced, tmp_path, monkeypatch):  # noqa: F811
    """Hold real post-commit maintenance until the test joins that exact Run."""
    import sys
    from concurrent.futures import Future
    from threading import Event

    from dsnnml.service.job_manager import JobManager

    entered, release, joined = Event(), Event(), Event()
    owned = []
    cleanup = JobManager._cleanup_succeeded_deferred_checkpoints
    future_result = Future.result
    shutdown = JobManager.shutdown
    wait_status = _wait_status

    def held_cleanup(manager, job_id, *, recipe):
        if manager.get(job_id).get("summary", {}).get("resumed_from_epoch") == 2:
            with manager._lock:
                owned.append(manager._futures[job_id])
            entered.set()
            assert release.wait(10), "owned deferred cleanup was not joined"
        return cleanup(manager, job_id, recipe=recipe)

    def joined_result(future, *args, **kwargs):
        if any(future is item for item in owned):
            joined.set()
            release.set()
        return future_result(future, *args, **kwargs)

    def observed_status(client, job_id, **kwargs):
        result = wait_status(client, job_id, **kwargs)
        if result["status"] == "succeeded" and result.get("summary", {}).get("resumed_from_epoch") == 2:
            assert entered.wait(5), "did not reach owned post-success cleanup"
        return result

    def safe_shutdown(manager, *args, **kwargs):
        if entered.is_set():
            release.set()
        return shutdown(manager, *args, **kwargs)

    monkeypatch.setattr(JobManager, "_cleanup_succeeded_deferred_checkpoints", held_cleanup)
    monkeypatch.setattr(Future, "result", joined_result)
    monkeypatch.setattr(JobManager, "shutdown", safe_shutdown)
    monkeypatch.setattr(sys.modules[__name__], "_wait_status", observed_status)
    try:
        test_public_retries_keep_direct_epochs_until_task_success(produced, tmp_path)
        assert entered.is_set() and joined.is_set()
    finally:
        release.set()


@pytest.mark.parametrize("device", ["gpu", "cuda:0", "mps"])
def test_public_device_rejection_precedes_probe(produced, monkeypatch, device):  # noqa: F811
    _, recipe, artifact, parent = produced

    def forbidden(*args, **kwargs):
        pytest.fail("candidate admission must not probe GPU")

    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)
    with TestClient(create_app(jobs_dir=parent.parent, runner=forbidden)) as client:
        before = client.get("/jobs").json()
        request = {**body(artifact), "device": device}
        for endpoint, payload in (("/jobs/" + parent.name + "/candidates", request),
                ("/production-orders", {"name": "candidate device guard", "recipe_snapshot": recipe,
                    "data_bindings": {"surrogate.training_data": artifact}, "device": device})):
            response = client.post(endpoint, json=payload)
            assert response.status_code == 422, response.text
            assert response.json()["error"]["code"] in {"COMPUTE_DEVICE_UNSUPPORTED", "INVALID_COMPUTE_DEVICE"}
        assert before == client.get("/jobs").json()


def test_failure_after_completed_node_keeps_progress_and_retry_republishes(produced, monkeypatch):  # noqa: F811
    _, _, artifact, parent = produced

    def fail_finalization(**kwargs):
        raise RuntimeError("injected after complete node before task success")

    request = body(artifact)
    request.update(epochs=1, assessment=None)
    with TestClient(create_app(jobs_dir=parent.parent)) as client:
        # Keep the actual default invocation identity; fail the host-owned
        # post-node acceptance boundary, not an untrusted wrapper runner.
        monkeypatch.setattr(client.app.state.manager, "_apply_acceptance", fail_finalization)
        ref, info = submit(client, parent.name, request)
        assert info["status"] == "failed" and "after complete node" in info["error"], info
        source = parent.parent / ref["job_id"]
        assert list((source / "checkpoints/field_candidate_in_progress").glob("*-resume.json"))
        assert _stage_snapshot_location(source, "FieldSurrogate", "checkpoint")[0].is_file()
        saved = files(source)
    with TestClient(create_app(jobs_dir=parent.parent, max_workers=1)) as client:
        retry = client.post("/jobs/" + source.name + "/retry", json={"reason": "retry task finalization"})
        assert retry.status_code == 202, retry.text
        final = parent.parent / retry.json()["job_id"]
        info = _wait_terminal(client, final.name)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["resumed_from_epoch"] == 1
        assert info["summary"]["assessment_status"] == "not_requested"
        assert client.get("/jobs/" + final.name + "/model").status_code == 200
        card = client.get("/jobs/" + final.name + "/card").json()
        assert card["job_id"] == final.name and card["evaluation"]["diagnostics"]["raw_aggregate"]["rmse"] >= 0
        assert set(card["evaluation"]["metric_validity"]["per_variable"]) == set(card["evaluation"]["per_variable"])
        assert final in Path(card["artifacts"]["checkpoint"]).parents
        assert files(source) == saved


def test_corrupt_direct_epoch_is_rejected_not_restarted(produced, tmp_path):  # noqa: F811
    _, _, artifact, parent = produced
    point_file = tmp_path / "field-fault.txt"
    point_file.write_text("field_candidate_after_epoch_save", encoding="utf-8")
    with TestClient(create_app(jobs_dir=parent.parent, runner=_failed_field_runner(point_file))) as client:
        ref, info = submit(client, parent.name, body(artifact))
        assert info["status"] == "failed" and "field_candidate_after_epoch_save" in info["error"], info
        source = parent.parent / ref["job_id"]
        progress = source / "checkpoints/field_candidate_in_progress"
        path = next(progress.glob("*.pt"))
        path.write_bytes(path.read_bytes() + b"corruption")
        saved = files(source)
        preview = client.get("/jobs/" + source.name + "/checkpoint-validation").json()
        assert preview["nodes"][0]["status"] == "rejected", preview
    with TestClient(create_app(jobs_dir=parent.parent, max_workers=1)) as client:
        retry = client.post("/jobs/" + source.name + "/retry", json={"reason": "must reject corruption"})
        assert retry.status_code == 202, retry.text
        failed = parent.parent / retry.json()["job_id"]
        info = _wait_terminal(client, failed.name)
        assert info["status"] == "failed" and "no verified complete epoch" in info["error"], info
        assert not (failed / "card.json").exists()
        assert not list((failed / "checkpoints/field_candidate_in_progress").glob("*.pt"))
        assert saved == files(source)


def test_candidate_retraining_copies_configuration_not_weights(produced):  # noqa: F811
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
    from dsnnml.service.retraining import build_retraining_request
    from dsnnml.service.schemas import RetrainRequest

    _, recipe, artifact, parent = produced
    source_order = json.loads((parent / "order.json").read_text(encoding="utf-8"))
    source_order.update(recipe_snapshot=recipe, data_bindings={"surrogate.training_data": artifact})
    before = copy.deepcopy(source_order)
    request, provenance = build_retraining_request({"job_id": "candidate-source", "device": "cpu"},
        source_order, RetrainRequest())
    parameters = request.recipe_snapshot["nodes"][0]["parameters"]
    assert "incremental" not in parameters and "seed" not in parameters
    assert parameters["batch_size"] == recipe["nodes"][0]["parameters"]["batch_size"]
    assert set(provenance["removed_parent_settings"]) == {"surrogate.seed", "surrogate.incremental"}
    assert request.initialization_policy == "fresh" and before == source_order
    graph = ModelGraph.from_dict(request.recipe_snapshot)
    assert GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)).node_id("FieldSurrogate") == "surrogate"


@pytest.mark.parametrize("key,value", [("epochs", True), ("epochs", 257), ("batch_size", 1025),
    ("lr", float("nan")), ("seed", -1), ("seed", 2**32)])
def test_direct_graph_candidate_budget_is_not_a_bypass(produced, key, value):  # noqa: F811
    from dsnnml.domain.execution import GraphExecutionProfile
    from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

    _, recipe, _, _ = produced
    recipe = copy.deepcopy(recipe)
    recipe["nodes"][0]["parameters"][key] = value
    with pytest.raises(ValueError):
        graph = ModelGraph.from_dict(recipe)
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
