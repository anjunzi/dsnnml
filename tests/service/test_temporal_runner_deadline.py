"""The real Run process backend must bound strict delivery, not all training."""

import json

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeExecutionError, NodeRunnerRegistry
from dsnnml.service.runner import (
    DefaultJobRunner,
    JobContext,
    build_production_node_runner_registry,
)
from dsnnml.service.s3_temporal_recovery import PRETRAINING_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_execution import started_retry


def blocked_after_real_export(context):
    import os
    import time
    from pathlib import Path
    from unittest.mock import patch

    from dsnnml.service.temporal_field_execution import execute_temporal_node

    original = os.replace

    def replaced(left, right):
        original(left, right)
        if Path(right).name == "blackbox_step.onnx":
            context.runtime.workspace_path("delivery-blocked.json").write_text(
                json.dumps({"after_real_export": True}), encoding="utf-8")
            time.sleep(60)
            raise AssertionError("strict Run delivery escaped its thirty-second budget")

    with patch("os.replace", side_effect=replaced):
        return execute_temporal_node(context)


def process_registry(component):
    if component != "PODDecoder":
        return build_production_node_runner_registry(component)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, blocked_after_real_export))
    return registry


def test_real_run_backend_stops_strict_delivery_at_original_budget(tmp_path):
    order, jobs, repository, registered, token = started_retry(tmp_path)
    root = jobs / "pending-child"
    before = snapshot(jobs / "source")
    context = JobContext(job_id="pending-child", device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            PRETRAINING_FIELD: registered[PRETRAINING_FIELD],
            "stage_restore_sources": [("source", jobs / "source/stages")],
            "run_resume_sources": [("source", jobs / "source")]})
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(process_registry))
    try:
        with pytest.raises(NodeExecutionError, match="exceeded 30 seconds"):
            DefaultJobRunner(execution_backends=backends)(context)
        assert json.loads((root / "delivery-blocked.json").read_text("utf-8")) == {"after_real_export": True}
        assert context.model_path.is_file() and not context.card_path.exists()
        assert snapshot(jobs / "source") == before
        assert list((root / "checkpoints/in_progress").glob("*-resume.json"))
        journal = repository.get_run("pending-child")[authority.FIELD]
        assert len(journal["processes"]) == 3
        assert all(entry["state"] == "stopped" for entry in journal["processes"].values())
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})
