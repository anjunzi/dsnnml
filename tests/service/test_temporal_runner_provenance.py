"""Original Run runner must carry admitted temporal phase provenance unchanged.

Internal synthetic order only: this does not bypass the public S3 allowlist.
"""

import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.s3_temporal_recovery import PRETRAINING_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_api import recipe
from tests.service.test_temporal_field_execution import source
from tests.service.test_temporal_pretraining_execution import started_retry


@pytest.mark.parametrize("fault", ["stable", "final_source", "final_checkpoint", "final_model"])
def test_run_runner_keeps_admitted_failed_phase_through_delivery(tmp_path, monkeypatch, fault):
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
    delivered = False
    try:
        if fault != "stable":
            original, changed = Path.write_text, []
            mutations = []

            def written(path, data, *args, **kwargs):
                result = original(path, data, *args, **kwargs)
                if path == context.card_path and "model_contract" in json.loads(data) and not changed:
                    changed.append(snapshot(root / "checkpoints"))
                    pointer = (next((jobs / "source/stages").glob("*.json")) if fault == "final_source"
                               else next((root / "checkpoints/in_progress").glob("*-resume.json"))
                               if fault == "final_checkpoint" else context.model_path)
                    saved = pointer.read_bytes()
                    pointer.write_bytes(saved + b" ")
                    mutations.append((pointer, saved))
                return result

            with monkeypatch.context() as patch:
                patch.setattr(Path, "write_text", written)
                with pytest.raises(RecoveryStopUnverifiedError if fault == "final_source" else ValueError):
                    DefaultJobRunner()(context)
            pointer, saved = mutations[0]
            if fault == "final_checkpoint":
                changed[0][str(pointer)] = hashlib.sha256(saved + b" ").hexdigest()
            assert changed and snapshot(root / "checkpoints") == changed[0]
            assert pointer.read_bytes() == saved + b" "
            assert context.model_path.is_file() and context.card_path.is_file()
            return
        DefaultJobRunner()(context)
        card = json.loads(context.card_path.read_text("utf-8"))
        assert card["training"].get("pretraining_source_job_id") == "source"
        assert card["training"]["resumed_from_epoch"] == 0
        checkpoint = next((root / "checkpoints/in_progress").glob("*.pt"))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert payload["s3_temporal_checkpoint"]["source_pretraining"] == registered[PRETRAINING_FIELD]
        assert snapshot(jobs / "source") == before
        assert context.model_path.is_file()
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run("pending-child"),
            "status": "succeeded" if delivered else "failed"})


@pytest.mark.parametrize("empty_source", [None, ""])
def test_fresh_strict_run_does_not_invent_a_recovery_source(tmp_path, empty_source):
    order = {"order_id": "fresh-temporal-order", "recipe_snapshot": recipe(),
        "data_bindings": {"pod.snapshots": source(tmp_path).to_dict()}, "initialization_policy": "fresh",
        "requested_delivery_format": "onnx", "s3_input_binding": {"contract": "internal-runner-test-only"}}
    jobs, run_id = tmp_path / "jobs", "fresh-temporal"
    root = jobs / run_id
    root.mkdir(parents=True)
    repository = ProductionOrderRepository(jobs)
    initial = {"job_id": run_id, "order_id": order["order_id"], "status": "pending",
        "source_job_id": empty_source, "root_job_id": run_id, "attempt": 1,
        "device": "cpu", "execution_mode": "thread", "delivery_options": {}}
    repository.reserve(order=order, job_id=run_id, initial_run=initial,
        request_fingerprint="synthetic-fresh-run", idempotency_key=None)
    repository.upsert_run({**initial, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root, events_path=root / "events.jsonl",
        card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token})
    delivered = False
    try:
        DefaultJobRunner()(context)
        training = json.loads(context.card_path.read_text("utf-8"))["training"]
        assert training["resumed_from_epoch"] == 0 and training["resume_source_job_id"] == ""
        assert "pretraining_source_job_id" not in training
        payload = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                             map_location="cpu", weights_only=True)
        assert "source_checkpoint" not in payload["s3_temporal_checkpoint"]
        assert "source_pretraining" not in payload["s3_temporal_checkpoint"]
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if delivered else "failed"})
