"""The Run interface rejects altered private dispatch inputs before any node."""

from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.s3_temporal_recovery import PRETRAINING_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_execution import started_retry


def test_strict_runner_rejects_changed_dispatch_graph_before_start(tmp_path):
    order, jobs, repository, registered, token = started_retry(tmp_path)
    root = jobs / "pending-child"
    changed = deepcopy(order["recipe_snapshot"])
    next(node for node in changed["nodes"] if node["component"] == "LSTMBlackbox")["parameters"]["hidden_dims"] = [8]
    context = JobContext(job_id="pending-child", device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": changed,
            "order_repository": repository, "ordinary_launch_token": token,
            PRETRAINING_FIELD: registered[PRETRAINING_FIELD],
            "stage_restore_sources": [("source", jobs / "source/stages")],
            "run_resume_sources": [("source", jobs / "source")]})
    before = snapshot(jobs / "source")
    try:
        with pytest.raises(ValueError, match="immutable order"):
            DefaultJobRunner()(context)
        assert repository.get_run("pending-child")[authority.FIELD]["processes"] == {}
        assert not list(root.rglob("*.pt"))
        assert not context.model_path.exists() and not context.card_path.exists()
        assert snapshot(jobs / "source") == before
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"), "status": "failed"})
