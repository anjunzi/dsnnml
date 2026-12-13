"""Internal Run adapter acceptance; no public training admission or status writes."""

import copy
import json

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.domain.execution import (
    GraphExecutionProfile,
)
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.cnn_temporal_job import run_cnn_temporal_job
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.contracts.test_file_contracts import _load_schema, _validate
from tests.service.test_cnn_temporal_execution import graph, inline
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_stage import case as case
from tests.service.test_cnn_temporal_training import Interrupt


@pytest.fixture
def context(case, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = case["workspace"]
    recipe = graph(case)
    return JobContext(job_id=root.name, device="cpu", job_dir=root, events_path=root / "events.jsonl",
        card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"model_graph": recipe, "production_order": {"order_id": "cpu-test-order",
            "recipe_snapshot": copy.deepcopy(recipe), "data_bindings": {"cnn.training_data": case["artifact"]},
            "requested_delivery_format": "onnx", "initialization_policy": "runtime_policy"}})


def test_real_run_contract_card_and_zero_update_reuse(context, case, monkeypatch):
    before = files(case["parent"])
    result = run_cnn_temporal_job(context)  # Real CPU child processes.
    card = json.loads(context.card_path.read_text(encoding="utf-8"))
    _validate(_load_schema("model-card.schema.json"), card)
    assert card["model_contract"]["execution_shape"] == "cnn_temporal_v1"
    assert card["model_contract"]["output_asset_count"] == 1
    assert result["delivery_capability"]["primary_artifact_ready"]
    assert result["delivery_capability"]["available_formats"] == ["onnx"]
    assert not result["production_ready"]
    base = context.job_dir / "cnn_temporal/base_card.json"
    assert "model_contract" not in json.loads(base.read_text(encoding="utf-8"))
    original_base = base.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("Run retry trained"))
    assert run_cnn_temporal_job(context, backend=inline())["delivery_reused"]
    assert base.read_bytes() == original_base and files(case["parent"]) == before
    assert "acceptance" not in card  # JobManager owns acceptance and terminal status.


@pytest.mark.parametrize("fault", ["device", "fresh", "fmu", "options", "binding", "graph", "path", "resume"])
def test_invalid_context_rejected_before_execution(context, monkeypatch, fault):
    import dsnnml.service.cnn_temporal_job as module
    monkeypatch.setattr(module, "run_cnn_temporal_graph", lambda *a, **k: pytest.fail("invalid context executed"))
    order = context.extra["production_order"]
    if fault == "device":
        context.device = "cuda:-1"
    elif fault == "fresh":
        order["initialization_policy"] = "fresh"
        order.pop("order_id")  # Fresh is supported, but never without an order.
    elif fault == "fmu":
        order["requested_delivery_format"] = "fmu"
    elif fault == "options":
        context.delivery_options = {"onnx_simplify": True}
    elif fault == "binding":
        order["data_bindings"] = {}
    elif fault == "graph":
        context.extra["model_graph"]["nodes"][1]["parameters"]["epochs"] += 1
    elif fault == "path":
        context.card_path = context.job_dir / "other.json"
    else:
        context.extra["run_resume_sources"] = [("../wrong", context.job_dir.parent)]
    with pytest.raises(ValueError):
        run_cnn_temporal_job(context, backend=inline())


def test_cancel_after_delivery_retains_checkpoint_and_no_root_card(context, monkeypatch):
    context.cancellation_token = Interrupt("cnn_temporal_before_root_card")
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_job(context, backend=inline())
    assert not context.card_path.exists()
    assert (context.job_dir / "cnn_temporal_publication.json").exists()
    before = files(context.job_dir / "cnn_temporal_training")
    context.cancellation_token = None
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("canceled delivery retrained"))
    assert run_cnn_temporal_job(context, backend=inline())["delivery_reused"]
    assert files(context.job_dir / "cnn_temporal_training") == before


def test_root_card_conflict_not_overwritten(context):
    context.card_path.write_text('{"unrelated": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="root card conflicts"):
        run_cnn_temporal_job(context, backend=inline())
    assert json.loads(context.card_path.read_text(encoding="utf-8")) == {"unrelated": True}


def test_public_compiler_and_default_runner_route_controlled_graph(context, monkeypatch):
    import dsnnml.service.cnn_temporal_job as module
    model = ModelGraph.from_dict(context.extra["model_graph"])
    assert GraphExecutionProfile.compile(model, ExecutionPlanner.build(model)).shape.value == "cnn_temporal_v1"
    monkeypatch.setattr(module, "run_cnn_temporal_job", lambda ctx, **kwargs: {"routed": ctx is context})
    assert DefaultJobRunner()(context) == {"routed": True}
    assert not context.card_path.exists()


def test_explicit_run_context_resume_preserves_parent(context, monkeypatch):
    context.cancellation_token = Interrupt()
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_job(context, backend=inline())
    old = context.job_dir
    before = files(old)
    root = old.parent / "run-adapter-retry"
    root.mkdir()
    context.job_id, context.job_dir = root.name, root
    context.card_path, context.model_path = root / "card.json", root / "onnx/blackbox_step.onnx"
    context.events_path = root / "events.jsonl"
    context.extra["run_resume_sources"] = [(old.name, old)]
    context.cancellation_token = None
    result = run_cnn_temporal_job(context, backend=inline())
    assert result["delivery_capability"]["primary_artifact_ready"]
    assert files(old) == before
    assert json.loads(context.card_path.read_text(encoding="utf-8"))["job_id"] == root.name


def test_missing_explicit_checkpoint_does_not_train_fresh(context, monkeypatch):
    import dsnnml.service.cnn_temporal_execution as execution
    # Seal a source runtime but fail before any node can train.
    with monkeypatch.context() as patch:
        patch.setattr(execution.StagedDagExecutor, "execute", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("early failure")))
        with pytest.raises(RuntimeError, match="early failure"):
            run_cnn_temporal_job(context, backend=inline())
    old = context.job_dir
    root = old.parent / "missing-epoch-retry"
    root.mkdir()
    context.job_id, context.job_dir = root.name, root
    context.card_path, context.model_path = root / "card.json", root / "onnx/blackbox_step.onnx"
    context.events_path = root / "events.jsonl"
    context.extra["run_resume_sources"] = [(old.name, old)]
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("missing explicit checkpoint trained fresh"))
    from dsnnml.service.node_runner import NodeExecutionError
    with pytest.raises(NodeExecutionError):
        run_cnn_temporal_job(context, backend=inline())
    assert not context.card_path.exists()


def test_root_card_io_failure_keeps_registered_delivery_retryable(context, monkeypatch):
    import dsnnml.service.cnn_temporal_job as module
    with monkeypatch.context() as patch:
        replace = module.os.replace
        def fail_card(src, dst):
            if dst == context.card_path:
                raise OSError("root card write failure")
            return replace(src, dst)
        patch.setattr(module.os, "replace", fail_card)
        with pytest.raises(OSError, match="root card write failure"):
            run_cnn_temporal_job(context, backend=inline())
    assert not context.card_path.exists()
    assert not list(context.job_dir.glob(".cnn-run-card-*"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("card retry trained"))
    assert run_cnn_temporal_job(context, backend=inline())["delivery_reused"]


def test_internal_recovery_contract_distinguishes_frozen_cnn(context):
    from dsnnml.domain.execution import ExecutionShape
    from dsnnml.domain.recovery_capabilities import recovery_capabilities
    from dsnnml.domain.training_capabilities import training_capabilities
    model = ModelGraph.from_dict(context.extra["model_graph"])
    profile = GraphExecutionProfile(ExecutionShape.CNN_TEMPORAL, model, ExecutionPlanner.build(model))
    nodes = recovery_capabilities(profile)["nodes"]
    assert nodes[0]["internal_progress_status"] == "not_applicable"
    assert nodes[0]["granularities"] == []
    assert nodes[1]["granularities"] == ["completed_epoch"]
    modes = training_capabilities(profile)["modes"]
    retrain = next(m for m in modes if m["operation"] == "retrain")
    assert retrain["status"] == "conditional"
    assert retrain["endpoint"] == "POST /jobs/{job_id}/retrain"
    assert any("不重新训练CNN" in note for note in retrain["requirements_zh"])
    assert next(m for m in modes if m["operation"] == "fine_tune")["status"] == "unsupported"
