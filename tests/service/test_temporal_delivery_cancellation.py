"""Cancellation during real decoder ancestry inspection is not corrupt evidence."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD, context_for
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_phase_delivery import decoder_context
from tests.service.test_temporal_phase_lineage import mixed_proposal
from tests.service.test_temporal_pretraining_execution import completed_phase_retry, execute


def cancel_on_ancestor_read(context):
    from dsnnml.service.pod_projection_worker import _SLOT
    from dsnnml.service.temporal_field_execution import execute_temporal_node

    source = context.runtime.sibling_workspace("pending-child") / "checkpoints/in_progress"
    original, requested = Path.open, []

    def opened(path, *args, **kwargs):
        if path.parent == source and not requested:
            # The same file is also read before numerical inspection. Request
            # cancellation only while the original numerical slot is occupied.
            acquired = _SLOT.acquire(blocking=False)
            if acquired:
                _SLOT.release()
            else:
                requested.append(True)
                context.cancellation_token.request("synthetic cancellation during ancestor read")
        return original(path, *args, **kwargs)

    try:
        with patch.object(Path, "open", opened):
            return execute_temporal_node(context)
    finally:
        released = _SLOT.acquire(blocking=False)
        if released:
            _SLOT.release()
        context.runtime.workspace_path("cancel-observation.json").write_text(
            json.dumps({"requested_during_ancestor_read": bool(requested), "slot_released": released}),
            encoding="utf-8")


def stall_on_ancestor_read(context):
    import time

    from dsnnml.service.pod_projection_worker import _SLOT
    from dsnnml.service.temporal_field_execution import execute_temporal_node

    source = context.runtime.sibling_workspace("pending-child") / "checkpoints/in_progress"
    original = Path.open

    def opened(path, *args, **kwargs):
        if path.parent == source:
            acquired = _SLOT.acquire(blocking=False)
            if acquired:
                _SLOT.release()
            else:
                context.runtime.workspace_path("stalled-ancestor.json").write_text(
                    json.dumps({"inside_numerical_slot": True}), encoding="utf-8")
                # A bounded synthetic blocked filesystem read; the original
                # thirty-second supervisor must stop the worker first.
                time.sleep(60)
                raise AssertionError("blocked decoder escaped its original deadline")
        return original(path, *args, **kwargs)

    with patch.object(Path, "open", opened):
        return execute_temporal_node(context)


@pytest.mark.parametrize("fault", ["cancel", "blocked_read"])
def test_interrupt_during_decoder_ancestor_read_preserves_sources_and_stop(tmp_path, fault):
    jobs, _, _, _ = completed_phase_retry(tmp_path)
    repository = ProductionOrderRepository(jobs)
    order = repository.get_run_with_order("source")["order"]
    preserved = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = mixed_proposal(order, guard["ordinary_recovery"], "canceled-delivery")
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    authority.require_dispatch(repository, "canceled-delivery")
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, "canceled-delivery", order, "thread")
    root = jobs / "canceled-delivery"
    root.mkdir()
    store = StageManifestStore(root / "stages", restore_sources=[("pending-child", jobs / "pending-child/stages")])
    try:
        pod_context = context_for(order, jobs, "canceled-delivery", source_claim=registered[TRAINING_FIELD])
        pod_context = replace(pod_context, runtime=replace(pod_context.runtime,
            metadata={**pod_context.runtime.metadata, "resume_source_run_id": "pending-child",
                "ordinary_launch_token": token, "executor": "node_process"}))
        pod = store.restore(pod_context)
        assert pod is not None
        assert repository.get_run("canceled-delivery")[authority.FIELD]["temporal_import"]["state"] == "completed"
        network = context_for(order, jobs, "canceled-delivery", component="LSTMBlackbox",
            upstream=pod.output_artifacts["coefficients"], source_claim=registered[TRAINING_FIELD])
        network = replace(network, runtime=replace(network.runtime, metadata={**network.runtime.metadata,
            "resume_source_run_id": "pending-child", "ordinary_launch_token": token, "executor": "node_process"}))
        learned = execute(network, store)
        upstream = learned.output_artifacts["predicted_coefficients"]
        progress, weights = snapshot(root / "checkpoints"), upstream.local_path().read_bytes()
        context = decoder_context(order, network, upstream)
        request = NodeExecutionRequest(request_id=f"canceled-delivery:{context.stage_id}:{context.node_id}",
                                       envelope=context.envelope, runtime=context.runtime)
        registry = NodeRunnerRegistry()
        handler = cancel_on_ancestor_read if fault == "cancel" else stall_on_ancestor_read
        registry.register(FunctionNodeRunner("PODDecoder", handler))
        if fault == "cancel":
            with pytest.raises(CancellationRequested, match="temporal_delivery_ancestor_inspected"):
                NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
            assert json.loads((root / "cancel-observation.json").read_text("utf-8")) == {
                "requested_during_ancestor_read": True, "slot_released": True}
        else:
            with pytest.raises(NodeExecutionError, match="exceeded 30 seconds"):
                NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=store)
            assert json.loads((root / "stalled-ancestor.json").read_text("utf-8")) == {
                "inside_numerical_slot": True}
        assert not (root / "onnx/blackbox_step.onnx").exists()
        assert not (root / "card.json").exists()
        assert snapshot(root / "checkpoints") == progress
        assert upstream.local_path().read_bytes() == weights
        assert all(snapshot(jobs / name) == files for name, files in preserved.items())
        stage = json.loads(store._path(context).read_text("utf-8"))
        assert stage["status"] == ("canceled" if fault == "cancel" else "failed")
        journal = repository.get_run("canceled-delivery")[authority.FIELD]
        assert journal["processes"][request.request_id]["state"] == "stopped"
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("canceled-delivery"), "status": "failed"})
