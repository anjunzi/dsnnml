"""Real Run orchestration of a trained child of a proven unstarted root."""

import json

import onnx  # noqa: F401 -- native import order; isort: skip

import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.s3_temporal_recovery import FIELD, TRAINING_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_phase_lineage import mixed_proposal
from tests.service.test_temporal_pretraining_execution import completed_phase_retry


def test_third_run_runner_restores_complete_budget_without_retraining(tmp_path):
    jobs, _, _, _ = completed_phase_retry(tmp_path)
    repository = ProductionOrderRepository(jobs)
    order = repository.get_run_with_order("source")["order"]
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    parent = torch.load(next((jobs / "pending-child/checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = mixed_proposal(order, guard["ordinary_recovery"], "third-runner")
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    authority.require_dispatch(repository, "third-runner")
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, "third-runner", order, "thread")
    root = jobs / "third-runner"
    root.mkdir()
    context = JobContext(job_id="third-runner", device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            FIELD: registered[FIELD], TRAINING_FIELD: registered[TRAINING_FIELD],
            "stage_restore_sources": [("pending-child", jobs / "pending-child/stages")],
            "run_resume_sources": [("pending-child", jobs / "pending-child")]})
    delivered = False
    try:
        DefaultJobRunner()(context)
        training = json.loads(context.card_path.read_text("utf-8"))["training"]
        assert training["resumed_from_epoch"] == 2 and training["resume_source_job_id"] == "pending-child"
        assert "pretraining_source_job_id" not in training
        child = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                           map_location="cpu", weights_only=True)
        assert child["completed_epoch"] == parent["completed_epoch"] == 2
        assert child["ordinary_state"]["history"] == parent["ordinary_state"]["history"]
        for name, value in parent["ordinary_state"]["best_state_dict"].items():
            assert torch.equal(child["ordinary_state"]["best_state_dict"][name], value)
        assert child["s3_temporal_checkpoint"]["source_checkpoint"] == registered[TRAINING_FIELD]
        assert all(snapshot(jobs / name) == files for name, files in before.items())
        assert context.model_path.is_file()
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("third-runner"),
            "status": "succeeded" if delivered else "failed"})
