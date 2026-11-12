"""Qualified controller assembly, tiny ONNX load only; never invoke fit."""

import json
import os
from functools import partial

import pytest

from dsnnml.service.cnn_control import (
    CNNControlSession,
    create_qualified_cnn_control,
    execute_qualified_cnn_control,
)
from dsnnml.service.cnn_control_qualification import MaintainerControlQualifications
from dsnnml.service.cnn_control_registry import CNNControlRegistry
from dsnnml.service.node_worker import NodeProcessExecutor
from tests.service.test_cnn_control_qualification import manifest
from tests.service.test_cnn_control_registry import report
from tests.service.test_cnn_control_request_binding import prepared


def _assembly_probe(context, *, plan, registry, qualifications):
    from dsnnml.service.node_runner import NodeExecutionResult

    session = create_qualified_cnn_control(context, plan, registry, qualifications)
    return NodeExecutionResult(metrics={"remaining": session.check_budget()}, outputs={"identity": session.identity})


def assembly(tmp_path, monkeypatch):
    from dsnnml.service import cnn_control_registry
    from tests.service.test_cnn_control_preview import source

    repo, plan, request = prepared(tmp_path)
    raw, _ = source()
    monkeypatch.setattr(cnn_control_registry, "preview_cnn_control_policy", report)
    registry = CNNControlRegistry(tmp_path / "registry")
    registry.register(raw, plan)  # mock preflight; real immutable registry IO
    path = tmp_path / "qualifications.json"
    path.write_text(json.dumps(manifest(plan)), encoding="utf-8")
    qualifications = MaintainerControlQualifications(path)
    context = NodeProcessExecutor._context(request, None)
    context.remaining_budget = lambda: 10
    return context, plan, registry, qualifications, path


def test_assemble_existing_session_from_registered_bytes_and_current_approval(tmp_path, monkeypatch):
    context, plan, registry, qualifications, _ = assembly(tmp_path, monkeypatch)
    session = create_qualified_cnn_control(context, plan, registry, qualifications)
    assert type(session) is CNNControlSession
    assert session.identity["run_id"] == "root" and session.identity["node_id"] == "cnn"
    assert session.check_budget() == 10
    assert session._committer is None  # no optimizer, fit or checkpoint publication


@pytest.mark.parametrize("metadata", [
    {"control_origin_run_id": "root"},
    {"resume_source_run_id": "parent"},
    {"resume_source_run_id": "parent", "control_origin_run_id": "root", "control_source_manifest_sha256": "a" * 64},
    {"resume_source_run_id": "parent", "control_origin_run_id": "origin", "control_source_manifest_sha256": "bad"},
    {"resume_source_run_id": "../parent", "control_origin_run_id": "origin", "control_source_manifest_sha256": "a" * 64},
    {"resume_source_run_id": "root", "control_origin_run_id": "origin", "control_source_manifest_sha256": "a" * 64},
])
def test_incomplete_or_invalid_resume_routing_never_loads_policy(tmp_path, monkeypatch, metadata):
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    context, plan, registry, qualifications, _ = assembly(tmp_path, monkeypatch)
    context.runtime.metadata.update(metadata)
    monkeypatch.setattr(FixedLearningRatePolicy, "__init__", lambda *a, **k: pytest.fail("invalid routing must not load"))
    with pytest.raises(ValueError):
        create_qualified_cnn_control(context, plan, registry, qualifications)


@pytest.mark.parametrize("fault", ["missing", "revoked", "expired", "no_callback", "wrong_parameters"])
def test_invalid_assembly_never_loads_policy(tmp_path, monkeypatch, fault):
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    context, plan, registry, qualifications, path = assembly(tmp_path, monkeypatch)
    monkeypatch.setattr(FixedLearningRatePolicy, "__init__", lambda *a, **kw: pytest.fail("unexpected policy load"))
    if fault == "missing":
        path.unlink()
    elif fault == "revoked":
        path.write_text(json.dumps(manifest(plan, "revoked")), encoding="utf-8")
        context.runtime.metadata.update(qualified=True, training_ready=True)
    elif fault == "expired":
        context.remaining_budget = lambda: 0
    elif fault == "no_callback":
        context.remaining_budget = None
    else:
        context.envelope.parameters["channels"] = [2, 2]
    with pytest.raises((ValueError, TimeoutError)):
        create_qualified_cnn_control(context, plan, registry, qualifications)


@pytest.mark.parametrize("fault", ["revocation", "budget", "parameters"])
def test_loading_time_does_not_hide_revocation_or_exhaustion(tmp_path, monkeypatch, fault):
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    context, plan, registry, qualifications, path = assembly(tmp_path, monkeypatch)
    remaining = [10]
    context.remaining_budget = lambda: remaining[0]
    original = FixedLearningRatePolicy.__init__

    def load(self, *args, **kwargs):
        original(self, *args, **kwargs)
        if fault == "revocation":
            path.write_text(json.dumps(manifest(plan, "revoked")), encoding="utf-8")
        elif fault == "budget":
            remaining[0] = 0
        else:
            context.envelope.parameters["batch_size"] = 1

    monkeypatch.setattr(FixedLearningRatePolicy, "__init__", load)
    with pytest.raises((ValueError, TimeoutError), match="revoked|exhausted|changed"):
        create_qualified_cnn_control(context, plan, registry, qualifications)


def test_precanceled_assembly_does_not_load_policy(tmp_path, monkeypatch):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    context, plan, registry, qualifications, _ = assembly(tmp_path, monkeypatch)
    context.cancellation_token = CancellationToken()
    context.cancellation_token.request("test stop")
    monkeypatch.setattr(FixedLearningRatePolicy, "__init__", lambda *a, **kw: pytest.fail("unexpected load"))
    with pytest.raises(CancellationRequested, match="cnn_control_assembly"):
        create_qualified_cnn_control(context, plan, registry, qualifications)


def test_client_approval_object_is_not_qualification_source(tmp_path, monkeypatch):
    context, plan, registry, _, _ = assembly(tmp_path, monkeypatch)
    with pytest.raises(TypeError, match="service-owned"):
        create_qualified_cnn_control(context, plan, registry, {"qualified": True})


def test_internal_runner_passes_session_to_existing_executor_without_training(tmp_path, monkeypatch):
    from dsnnml.service import cnn_execution

    context, plan, registry, qualifications, _ = assembly(tmp_path, monkeypatch)
    received = []

    def execute(actual_context, *, _controller):
        assert actual_context is context and type(_controller) is CNNControlSession
        received.append(_controller)
        return "test-only-no-training"

    monkeypatch.setattr(cnn_execution, "execute_cnn_field", execute)
    assert execute_qualified_cnn_control(context, plan=plan, registry=registry,
        qualifications=qualifications) == "test-only-no-training"
    assert len(received) == 1


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows spawn budget transport")
def test_actual_worker_assembles_with_bound_budget_no_training(tmp_path, monkeypatch):
    from dsnnml.service.cnn_control_budget_clock import start_control_budget_clock
    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from tests.service.test_cnn_control_request_binding import reservation

    context, plan, registry, qualifications, _ = assembly(tmp_path, monkeypatch)
    from dsnnml.service.order_repository import ProductionOrderRepository
    repo = ProductionOrderRepository(tmp_path)
    request = NodeExecutionRequest(context.request_id, context.envelope, context.runtime)
    reserved = reservation(repo, plan, request)
    clocks = []
    runners = NodeRunnerRegistry()
    runners.register(FunctionNodeRunner("CNNFieldEncoder", partial(_assembly_probe,
        plan=plan, registry=registry, qualifications=qualifications)))
    result = NodeProcessExecutor(timeout_seconds=10).execute(runners, request,
        before_process_start=lambda: clocks.append(start_control_budget_clock(
            repo, reserved, request=request, plan=plan)), remaining_budget=lambda: clocks[0]())
    assert 0 < result.metrics["remaining"] < 10
    assert result.outputs["identity"]["run_id"] == "root"
