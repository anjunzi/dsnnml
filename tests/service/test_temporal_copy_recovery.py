"""Recover an owned incomplete copy from the verified root, preserving evidence."""

import hashlib
import json
import shutil
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml._paths import plain_path
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_retry import deliver_ready_retry


def test_copy_failure_retry_uses_verified_root_and_retains_incomplete_source(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    failed = jobs / "ready-pod-first-training"
    original_copy, interrupted = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == failed / "restored":
            assert not interrupted
            with Path(source).open("rb") as stream:
                prefix = stream.read(64)
            temporary.write_bytes(prefix)
            interrupted.append(temporary)
            raise OSError("synthetic recoverable partial POD copy")
        return original_copy(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic recoverable partial POD copy"):
            deliver_ready_retry(tmp_path, patch)
    repository = ProductionOrderRepository(jobs)
    record = repository.get_run_with_order(failed.name)
    order = record["order"]
    assert len(interrupted) == 1 and interrupted[0].stat().st_size == 64
    fact = record["run"][authority.FIELD]["temporal_import"]
    assert fact["failure_snapshot"]["copy"]["sha256"] == hashlib.sha256(interrupted[0].read_bytes()).hexdigest()
    before = {name: snapshot(jobs / name) for name in (failed.name, "pod-completed-before-network")}
    guard = authority.prepare_recovery(repository, failed.name, order)
    observation = guard["ordinary_recovery"]["temporal_import_failure"]
    assert observation["phase"] == "pod_copy_failed_before_first_training"
    assert observation["source_job_id"] == failed.name and observation["recovery_authorized"] is False
    assert observation["failure_snapshot"] == fact["failure_snapshot"]
    proposal = proposal_for(order, failed.name, "copy-import-followup")
    proposal.update(attempt=3, root_job_id="pod-completed-before-network")
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["source_job_id"] == failed.name
    authority.require_dispatch(repository, registered["job_id"])
    target = jobs / registered["job_id"]
    target.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, target.name, order, "thread")
    context = JobContext(job_id=target.name, device="cpu", job_dir=target,
        events_path=target / "events.jsonl", card_path=target / "card.json", model_path=target / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
               "order_repository": repository, "ordinary_launch_token": token,
               "stage_restore_sources": [(failed.name, failed / "stages")],
               "run_resume_sources": [(failed.name, failed)]})
    delivered = False
    try:
        DefaultJobRunner()(context)
        assert context.model_path.is_file()
        card = json.loads(context.card_path.read_text("utf-8"))
        assert card["training"]["pretraining_source_job_id"] == failed.name
        assert card["training"]["resumed_from_epoch"] == 0
        checkpoint = torch.load(next((target / "checkpoints/in_progress").glob("*.pt")),
                                map_location="cpu", weights_only=True)
        assert checkpoint["completed_epoch"] == 2
        assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"] == observation
        assert "source_checkpoint" not in checkpoint["s3_temporal_checkpoint"]
        nodes = repository.get_run(target.name)[authority.FIELD]["processes"].values()
        assert {entry["node_id"] for entry in nodes} == {"network", "decoder"}
        assert all(snapshot(jobs / name) == values for name, values in before.items())
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(target.name), "status": "succeeded" if delivered else "failed"})
