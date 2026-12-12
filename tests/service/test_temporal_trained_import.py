"""A trained-source import failure must recover real epochs, never reset them."""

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
from tests.service.test_s3_temporal_lineage import completed
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_trained_ancestry import deliver_trained_ready


def test_trained_source_copy_failure_keeps_epoch_budget_and_recovers_without_training(tmp_path, monkeypatch):
    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    parent = torch.load(next((jobs / "source/checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)
    assert parent["completed_epoch"] == 2
    failed = jobs / "trained-import-copy-failed"
    original, interrupted = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == failed / "restored":
            assert not interrupted
            with Path(source).open("rb") as stream:
                prefix = stream.read(64)
            temporary.write_bytes(prefix)
            interrupted.append(temporary)
            raise OSError("synthetic trained-source POD copy failure")
        return original(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic trained-source POD copy failure"):
            deliver_trained_ready((order, jobs, repository, "source"), failed.name)
    assert len(interrupted) == 1 and interrupted[0].stat().st_size == 64
    source = repository.get_run(failed.name)
    assert source["status"] == "failed" and source[authority.FIELD]["returned"] is True
    assert source[authority.FIELD]["processes"] == {}
    assert source[authority.FIELD]["temporal_import"]["state"] == "failed"
    assert source["s3_temporal_checkpoint_claim"]["completed_epoch"] == 2
    assert "s3_temporal_pretraining_claim" not in source
    assert not list((failed / "checkpoints/in_progress").glob("*.pt"))
    before = {name: snapshot(jobs / name) for name in ("source", failed.name)}
    guard = authority.prepare_recovery(repository, failed.name, order)
    guard["recheck"]()
    proposal = proposal_for(order, failed.name, "trained-import-final-delivery")
    proposal.update(root_job_id="source", attempt=3, **guard["temporal_retry_fields"])
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["source_job_id"] == failed.name
    assert registered["s3_temporal_checkpoint_claim"]["completed_epoch"] == 2
    assert "s3_temporal_pretraining_claim" not in registered
    authority.require_dispatch(repository, registered["job_id"])
    root = jobs / registered["job_id"]
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, root.name, order, "thread")
    context = JobContext(job_id=root.name, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [(failed.name, failed / "stages")],
            "run_resume_sources": [(failed.name, failed)]})
    delivered = False
    try:
        DefaultJobRunner()(context)
        child = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                           map_location="cpu", weights_only=True)
        assert child["completed_epoch"] == 2
        left, right = parent["ordinary_state"], child["ordinary_state"]
        assert set(left) == set(right)
        for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
            torch.testing.assert_close(right[key], left[key], rtol=0, atol=0)
        for key in ("schema", "context", "completed_epoch", "history", "best_epoch", "cuda_rng_state"):
            assert right[key] == left[key]
        assert json.loads(context.card_path.read_text("utf-8"))["training"]["resumed_from_epoch"] == 2
        assert context.model_path.is_file()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(root.name), "status": "succeeded" if delivered else "failed"})


