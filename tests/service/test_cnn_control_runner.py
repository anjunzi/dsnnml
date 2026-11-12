"""Production runner wiring; actual worker uses a no-training assembly probe."""

import json
import os

import pytest

from dsnnml.service import cnn_control_dispatch, run_delivery
from dsnnml.service.cnn_control import create_qualified_cnn_control
from dsnnml.service.cnn_control_budget import FIELD
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionResult
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_cnn_control_config import configured


def _stage_probe(context, *, plan, registry, qualifications):
    session = create_qualified_cnn_control(context, plan, registry, qualifications)
    return NodeExecutionResult(outputs={"summary": {"probe": True, "remaining": session.check_budget()}})


def _stage_fail(context, **kwargs):
    raise ValueError("controlled probe failure")


def ready(tmp_path, monkeypatch):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    repo = ProductionOrderRepository(tmp_path / "jobs")
    root = repo.jobs_dir / "root"
    root.mkdir()
    run = {"job_id": "root", "root_job_id": "root", "order_id": order["order_id"], "attempt": 1,
        "status": "running", "device": "cpu", "delivery_options": {}}
    repo.reserve(order=order, job_id="root", request_fingerprint="test", idempotency_key=None)
    repo.upsert_run(run)
    (root / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (root / "status.json").write_text(json.dumps(run), encoding="utf-8")
    context = JobContext("root", "cpu", root, root / "events.jsonl", root / "card.json",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"], "order_repository": repo})
    return repo, context, config


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned-tree control budget settlement")
def test_default_runner_control_branch_records_stage_and_reaches_delivery(tmp_path, monkeypatch):
    repo, ctx, config = ready(tmp_path, monkeypatch)
    monkeypatch.setattr(cnn_control_dispatch, "execute_qualified_cnn_control", _stage_probe)
    deliveries = []

    def finalize(actual, profile, summary, policy):
        deliveries.append((actual.job_id, profile.shape.value, policy))
        return summary  # probe has no model; do not fake actual ONNX delivery

    monkeypatch.setattr(run_delivery, "finalize_run_delivery", finalize)
    result = DefaultJobRunner(cnn_control_config=config)(ctx)
    assert result["probe"] is True and 0 < result["remaining"] < 30
    assert deliveries == [("root", "grid_regression", "runtime_policy")]
    stages = ctx.extra["stage_manifests"].list()
    assert len(stages) == 1 and stages[0]["status"] == "succeeded"
    assert repo.get_run("root")[FIELD]["active"] is None
    assert repo.get_run("root")[FIELD]["operations"]["cnn-control-root"]["state"] == "settled"
    before = {p.name: p.read_bytes() for p in (ctx.job_dir / "stages").glob("*.json")}
    ledger = repo.get_run("root")[FIELD]
    with pytest.raises(ValueError, match="recovery admission is required"):
        DefaultJobRunner(cnn_control_config=config)(ctx)
    assert before == {p.name: p.read_bytes() for p in (ctx.job_dir / "stages").glob("*.json")}
    assert repo.get_run("root")[FIELD] == ledger


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned-tree control budget settlement")
def test_control_failure_records_failed_stage_and_never_finalizes(tmp_path, monkeypatch):
    repo, ctx, config = ready(tmp_path, monkeypatch)
    monkeypatch.setattr(cnn_control_dispatch, "execute_qualified_cnn_control", _stage_fail)
    monkeypatch.setattr(run_delivery, "finalize_run_delivery", lambda *a: pytest.fail("unexpected delivery"))
    with pytest.raises(NodeExecutionError, match="controlled probe failure"):
        DefaultJobRunner(cnn_control_config=config)(ctx)
    assert ctx.extra["stage_manifests"].list()[0]["status"] == "failed"
    assert repo.get_run("root")[FIELD]["active"] is None


def test_job_context_override_is_rejected_before_reservation(tmp_path, monkeypatch):
    repo, ctx, config = ready(tmp_path, monkeypatch)
    ctx.delivery_options["onnx_simplify"] = False
    with pytest.raises(ValueError, match="differs from service authority"):
        DefaultJobRunner(cnn_control_config=config)(ctx)
    assert FIELD not in repo.get_run("root")
