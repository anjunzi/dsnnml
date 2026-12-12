"""Failed trained imports stay between actual checkpoints in the original Run chain."""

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


def retry_trained(source, target, *, failure=None):
    repository, parent, order = source
    jobs, source_id = parent.parent, parent.name
    guard = authority.prepare_recovery(repository, source_id, order)
    claim = guard["temporal_retry_fields"]["s3_temporal_checkpoint_claim"]
    actual_parent = torch.load(next((jobs / claim["run_id"] / "checkpoints/in_progress").glob("*.pt")),
                               map_location="cpu", weights_only=True)
    before = {r["run"]["job_id"]: snapshot(jobs / r["run"]["job_id"]) for r in guard["records"]}
    proposal = proposal_for(order, source_id, target)
    proposal.update(root_job_id=guard["records"][-1]["run"]["job_id"], attempt=len(guard["records"]) + 1,
                    **guard["temporal_retry_fields"])
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["source_job_id"] == source_id
    assert "s3_temporal_pretraining_claim" not in registered
    authority.require_dispatch(repository, target)
    root = jobs / target
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, target, order, "thread")
    context = JobContext(job_id=target, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [(source_id, parent / "stages")], "run_resume_sources": [(source_id, parent)]})
    copyfile, write_text, faults = shutil.copyfile, Path.write_text, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == root / "restored":
            assert not faults
            with Path(source).open("rb") as stream:
                prefix = stream.read(64)
            temporary.write_bytes(prefix)
            faults.append(temporary)
            raise OSError("synthetic trained-chain import copy failure")
        return copyfile(source, destination, *args, **kwargs)

    def written(path, text, *args, **kwargs):
        if path == context.card_path:
            faults.append(path)
            raise OSError("synthetic trained-chain card failure")
        return write_text(path, text, *args, **kwargs)

    delivered = False
    try:
        with pytest.MonkeyPatch.context() as patch:
            if failure == "copy":
                patch.setattr(shutil, "copyfile", copied)
                with pytest.raises(NodeExecutionError, match="synthetic trained-chain import copy failure"):
                    DefaultJobRunner()(context)
                assert len(faults) == 1 and faults[0].stat().st_size == 64
                assert not list((root / "checkpoints/in_progress").glob("*.pt"))
            elif failure == "card":
                patch.setattr(Path, "write_text", written)
                with pytest.raises(OSError, match="synthetic trained-chain card failure"):
                    DefaultJobRunner()(context)
                assert faults == [context.card_path]
            else:
                assert failure is None
                DefaultJobRunner()(context)
                assert json.loads(context.card_path.read_text("utf-8"))["training"]["resumed_from_epoch"] == 2
                delivered = True
        if failure != "copy":
            child = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")), map_location="cpu", weights_only=True)
            assert child["completed_epoch"] == actual_parent["completed_epoch"] == 2
            left, right = actual_parent["ordinary_state"], child["ordinary_state"]
            assert set(left) == set(right)
            for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
                torch.testing.assert_close(right[key], left[key], rtol=0, atol=0)
            for key in ("schema", "context", "completed_epoch", "history", "best_epoch", "cuda_rng_state"):
                assert right[key] == left[key]
            assert child["s3_temporal_checkpoint"]["source_checkpoint"] == claim
            assert context.model_path.is_file()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(target), "status": "succeeded" if delivered else "failed"})
    return repository, root, order


@pytest.fixture(scope="module")
def failed_import(tmp_path_factory):
    order, jobs, _ = completed(tmp_path_factory.mktemp("trained-chain"), supervised=True)
    repository = ProductionOrderRepository(jobs)
    return retry_trained((repository, jobs / "source", order), "first-trained-import-failure", failure="copy")


def test_six_run_chain_retains_consecutive_import_gaps_and_intermediate_checkpoint(failed_import):
    second = retry_trained(failed_import, "second-trained-import-failure", failure="copy")
    third = retry_trained(second, "trained-card-failure", failure="card")
    fourth = retry_trained(third, "third-trained-import-failure", failure="copy")
    repository, parent, order = fourth
    guard = authority.prepare_recovery(repository, parent.name, order)
    assert [r["run"]["job_id"] for r in guard["records"]] == [
        "third-trained-import-failure", "trained-card-failure", "second-trained-import-failure",
        "first-trained-import-failure", "source"]
    assert [r["run_id"] for r in guard["ordinary_recovery"]["temporal_training"]] == ["trained-card-failure", "source"]
    assert set(guard["ordinary_recovery"]["temporal_trained_imports"]) == {
        "first-trained-import-failure", "second-trained-import-failure", "third-trained-import-failure"}
    assert [r["completed_epoch"] for r in guard["ordinary_recovery"]["temporal_training"]] == [2, 2]
    guard["recheck"]()
    retry_trained(fourth, "sixth-final-delivery")
    final = repository.get_run("sixth-final-delivery")
    assert final["status"] == "succeeded" and final["attempt"] == 6
    assert final["source_job_id"] == parent.name and final["root_job_id"] == "source"
    assert final["s3_temporal_checkpoint_claim"]["run_id"] == "trained-card-failure"
