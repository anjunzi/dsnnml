"""Order/receipt transport boundaries without training or source-model loading."""

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service import cnn_temporal_execution as execution
from dsnnml.service import cnn_temporal_inference_metadata as descriptions
from dsnnml.service import cnn_temporal_job as jobs
from dsnnml.service.node_executor_policy import NodeExecutorKind
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeExecutionResult,
    NodeRuntimeResources,
)
from dsnnml.service.runner import JobContext
from tests.service.test_cnn_temporal_graph import recipe
from tests.service.test_cnn_temporal_source import body

RECEIPT = {"path": "inference_metadata.json", "size_bytes": 7, "checksum": "sha256:" + "c" * 64}
RECEIPT_KEY = "_cnn_temporal_inference_metadata_receipt"


@pytest.fixture
def transport(tmp_path, monkeypatch):
    request = body(tmp_path)
    parent, root = tmp_path / "source", tmp_path / "run"
    parent.mkdir()
    root.mkdir()
    canonical = execution._canonical_recipe(recipe(parent.name, "a" * 64, request["parameters"]))
    artifact = ArtifactRef.from_value(request["artifact"])
    order = dict(order_id="original-order", initialization_policy="fresh", requested_delivery_format="onnx",
                 recipe_snapshot=copy.deepcopy(canonical), data_bindings={"cnn.training_data": artifact.to_dict()})
    feature_bytes = b"opaque synthetic features; never deserialized"
    feature_path = root / "cnn_temporal_features.npz"
    feature_path.write_bytes(feature_bytes)
    stage = SimpleNamespace(artifact_path=feature_path, artifact_sha256=hashlib.sha256(feature_bytes).hexdigest(),
                            descriptor={"stage_identity": "feature-identity"}, reused=False)
    feature = execution._feature_ref(root, "cnn", stage)
    model = root / "onnx/blackbox_step.onnx"
    model.parent.mkdir()
    model.write_bytes(b"synthetic transport placeholder, never loaded")
    report = root / "report.json"
    report.write_text(json.dumps(dict(evaluation=dict(batch_size=16, summary={}, sample_count=3),
        training=dict(best_epoch=0, resumed_from_epoch=None, resumed_from_batch=None,
                      resume_source_job_id=None, checkpoint_interval_batches=0))), encoding="utf-8")
    base_card = root / "base-card.json"
    base_card.write_text(json.dumps({"job_id": root.name}), encoding="utf-8")
    calls = []
    def forbidden(*args, **kwargs):
        pytest.fail("transport check must not execute real training/delivery")
    monkeypatch.setattr(execution, "run_cnn_temporal_training", forbidden)
    monkeypatch.setattr(execution, "run_cnn_temporal_delivery", forbidden)
    monkeypatch.setattr(execution, "prepare_cnn_temporal_stage", lambda **kwargs: stage)
    monkeypatch.setattr(execution, "inspect_cnn_temporal_delivery", lambda *args, **kwargs: {"report.json": report})
    monkeypatch.setattr(execution, "publish_cnn_temporal_delivery", lambda *args, **kwargs: {"model": model})
    monkeypatch.setattr(descriptions, "write_cnn_temporal_metadata", forbidden)
    return SimpleNamespace(root=root, parent=parent, recipe=canonical, artifact=artifact, order=order,
                           stage=stage, feature=feature, model=model, base_card=base_card, calls=calls)


def node_context(case, order):
    metadata = dict(execution_shape=execution.SHAPE, recipe_snapshot=case.recipe,
                    source_artifact=case.artifact.to_dict(), fresh_order_id="original-order",
                    resume_source_run_id=None)
    if order is not None:
        metadata["production_order"] = order
    payload = execution._runtime_payload(case.root.name, case.recipe, case.artifact, None, "original-order")
    (case.root / execution.RUNTIME).write_text(json.dumps(payload), encoding="utf-8")
    graph = ModelGraph.from_dict(case.recipe)
    envelope = NodeExecutionEnvelope.from_plan(graph, ExecutionPlanner.build(graph), "lstm",
        inputs={"features": case.feature}, execution_fingerprint="d" * 64)
    return NodeExecutionContext(component="LSTMBlackbox", node_id="lstm", stage_id=envelope.stage_id,
        inputs={"features": case.feature}, envelope=envelope,
        runtime=NodeRuntimeResources.from_local_workspace(case.root.name, case.root, device="cpu", metadata=metadata))


@pytest.mark.parametrize("fault", ["order", "recipe", "artifact"])
def test_changed_original_order_rejected_before_delivery(transport, fault):
    order = copy.deepcopy(transport.order)
    if fault == "order":
        order["order_id"] = "other-order"
    elif fault == "recipe":
        order["recipe_snapshot"]["nodes"][1]["parameters"]["lr"] = .002
    else:
        order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError, match="original metadata order differs"):
        execution.execute_cnn_temporal_node(node_context(transport, order))
    assert not (transport.root / "inference_metadata.json").exists()


@pytest.mark.parametrize("has_order", [False, True])
@pytest.mark.parametrize("has_receipt", [False, True])
def test_new_delivery_passes_original_order_and_only_actual_receipt(transport, monkeypatch, has_order, has_receipt):
    order = transport.order if has_order else None
    receipt = dict(RECEIPT) if has_receipt else None
    def deliver(**kwargs):
        transport.calls.append(("delivery", kwargs["inference_order"]))
        return {"model_identity": "model-identity"}
    def describe(context, *, model_path):
        assert model_path == transport.model
        assert context.runtime.metadata.get("production_order") == order
        transport.calls.append(("metadata", receipt))
        return receipt
    monkeypatch.setattr(execution, "run_cnn_temporal_delivery", deliver)
    monkeypatch.setattr(descriptions, "write_cnn_temporal_metadata", describe)
    result = execution.execute_cnn_temporal_node(node_context(transport, order))
    assert transport.calls == [("delivery", order), ("metadata", receipt)]
    assert ("inference_metadata" in result.outputs) is has_receipt
    if has_receipt:
        assert result.outputs["inference_metadata"] == RECEIPT
    assert result.outputs["summary"]["delivery_reused"] is False


def test_reused_delivery_still_validates_fit_but_never_backfills_description(transport, monkeypatch):
    (transport.root / execution.MANIFEST).write_text("{}", encoding="utf-8")
    fit = SimpleNamespace(model=object(), context=object(), best_epoch=0)
    def completed(**kwargs):
        assert kwargs["require_completed"] is True
        transport.calls.append("strict-fit")
        return SimpleNamespace(fit=fit)
    monkeypatch.setattr(execution, "run_cnn_temporal_training", completed)
    monkeypatch.setattr(execution, "_model_identity", lambda *args: "model-identity")
    result = execution.execute_cnn_temporal_node(node_context(transport, transport.order))
    assert transport.calls == ["strict-fit"]
    assert result.outputs["summary"]["delivery_reused"] is True
    assert "inference_metadata" not in result.outputs


@pytest.mark.parametrize("has_order", [False, True])
def test_graph_supplies_original_order_only_to_lstm(transport, monkeypatch, has_order):
    monkeypatch.setattr(execution, "_runtime_snapshot", lambda *args: None)
    class CaptureBackend:
        kind = NodeExecutorKind.INLINE
        def execute(self, request, **kwargs):
            transport.calls.append(request)
            output = {"features": transport.feature} if request.envelope.node_id == "cnn" else {
                "predictions": ArtifactRef.from_local_file("prediction", transport.model, kind="model", format="onnx")}
            result = NodeExecutionResult(output_artifacts=output)
            for key in ("node_id", "component", "stage_id"):
                setattr(result, key, getattr(request.envelope, key))
            return result
    order = transport.order if has_order else None
    execution.run_cnn_temporal_graph(transport.root, transport.recipe, transport.artifact.to_dict(),
        backend=CaptureBackend(), fresh_order_id="original-order", production_order=order)
    cnn, lstm = transport.calls
    assert "production_order" not in cnn.runtime.metadata
    assert lstm.runtime.metadata.get("production_order") == order
    assert ("production_order" in lstm.runtime.metadata) is has_order
    assert cnn.runtime.metadata["fresh_order_id"] == lstm.runtime.metadata["fresh_order_id"] == "original-order"


def job_context(case, policy):
    order = dict(case.order, initialization_policy=policy)
    return JobContext(job_id=case.root.name, device="cpu", job_dir=case.root,
        events_path=case.root / "events.jsonl", card_path=case.root / "card.json", model_path=case.model,
        extra={"production_order": order, "model_graph": case.recipe, RECEIPT_KEY: {"old": True}})


@pytest.mark.parametrize("policy", ["fresh", "runtime_policy"])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("has_receipt", [False, True])
def test_job_clears_stale_receipt_and_never_accepts_cached_receipt(transport, monkeypatch, policy, cache, has_receipt):
    ctx = job_context(transport, policy)
    result = NodeExecutionResult(outputs={"summary": {"stub": True}},
        artifacts={"model": str(transport.model), "base_card": str(transport.base_card)})
    result.cache_hit = cache
    if has_receipt:
        result.outputs["inference_metadata"] = dict(RECEIPT)
    def execute(*args, **kwargs):
        assert RECEIPT_KEY not in ctx.extra
        assert kwargs["production_order"] == (ctx.extra["production_order"] if policy == "fresh" else None)
        assert kwargs["fresh_order_id"] == ("original-order" if policy == "fresh" else None)
        return SimpleNamespace(output_result=result)
    monkeypatch.setattr(jobs, "run_cnn_temporal_graph", execute)
    monkeypatch.setattr(jobs, "finalize_run_delivery", lambda *args: {"stub": True})
    assert jobs.run_cnn_temporal_job(ctx) == {"stub": True}
    assert (RECEIPT_KEY in ctx.extra) is (has_receipt and not cache)
    if has_receipt and not cache:
        assert ctx.extra[RECEIPT_KEY] == RECEIPT
        assert ctx.extra[RECEIPT_KEY] is not result.outputs["inference_metadata"]


def test_job_clears_stale_receipt_even_when_cancelled_at_entry(transport):
    ctx = job_context(transport, "fresh")
    class Stop(Exception):
        pass
    class Cancellation:
        def raise_if_requested(self, point):
            assert point == "runner_start"
            raise Stop()
    ctx.cancellation_token = Cancellation()
    with pytest.raises(Stop):
        jobs.run_cnn_temporal_job(ctx)
    assert RECEIPT_KEY not in ctx.extra
    assert not ctx.card_path.exists()
