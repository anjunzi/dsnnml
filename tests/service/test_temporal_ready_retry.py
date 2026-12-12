"""A verified completed POD should be reused before the first LSTM training."""

import hashlib
import json

import onnx  # noqa: F401 -- native import order; isort: skip

import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_completed_pod_unstarted import completed_source
from tests.service.test_temporal_pretraining_registration import proposed


def deliver_ready_retry(tmp_path, monkeypatch):
    order, jobs, repository, source_id = completed_source(tmp_path, monkeypatch)
    guard = authority.prepare_recovery(repository, source_id, order)
    before = snapshot(jobs / source_id)
    proposal = proposed(order)
    proposal.update(job_id="ready-pod-first-training", source_job_id=source_id, root_job_id=source_id,
        retry_request_fingerprint=hashlib.sha256(json.dumps({"source_job_id": source_id, "reason": "synthetic"},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
                                                    ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed
    run_id = registered["job_id"]
    authority.require_dispatch(repository, run_id)
    root = jobs / run_id
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [(source_id, jobs / source_id / "stages")],
            "run_resume_sources": [(source_id, jobs / source_id)]})
    delivered = False
    try:
        DefaultJobRunner()(context)
        assert context.model_path.is_file() and context.card_path.is_file()
        stage = next(value for value in
            (json.loads(path.read_text("utf-8")) for path in (root / "stages").glob("*.json"))
            if value["component"] == "PODReducer")
        assert stage["cache_origin"]["source_job_id"] == source_id
        assert stage["cache_origin"]["temporal_pod_stage"] == guard["ordinary_recovery"]["temporal_pod_ready"]["pod_stage"]
        nodes = [entry["node_id"] for entry in repository.get_run(run_id)[authority.FIELD]["processes"].values()
                 if entry["role"] == "node"]
        assert "pod" not in nodes  # Reuse, not a second fit hidden behind the same basis.
        checkpoint = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                                map_location="cpu", weights_only=True)
        assert checkpoint["completed_epoch"] == 2
        assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"]["source_job_id"] == source_id
        assert not list((jobs / source_id).rglob("*-resume.json"))
        assert snapshot(jobs / source_id) == before
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if delivered else "failed"})
    return order, jobs, repository, run_id


def test_ready_pod_retry_imports_basis_and_performs_only_first_network_training(tmp_path, monkeypatch):
    deliver_ready_retry(tmp_path, monkeypatch)
