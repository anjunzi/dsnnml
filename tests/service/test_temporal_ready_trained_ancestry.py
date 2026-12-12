"""Training after an imported ready POD must retain that genuinely unstarted root."""

from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_retry import deliver_ready_retry


def trained_ready_failure(tmp_path, monkeypatch):
    card = tmp_path / "jobs/ready-pod-first-training/card.json"
    original, failures = Path.write_text, []

    def written(path, text, *args, **kwargs):
        if path == card:
            failures.append(path)
            raise OSError("synthetic ready-POD outer card failure")
        return original(path, text, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", written)
        with pytest.raises(OSError, match="synthetic ready-POD outer card failure"):
            deliver_ready_retry(tmp_path, patch)
    assert failures == [card]
    jobs = tmp_path / "jobs"
    repository = ProductionOrderRepository(jobs)
    run_id, root_id = "ready-pod-first-training", "pod-completed-before-network"
    record = repository.get_run_with_order(run_id)
    assert record["run"]["status"] == "failed"
    checkpoint = torch.load(next((jobs / run_id / "checkpoints/in_progress").glob("*.pt")),
                            map_location="cpu", weights_only=True)
    assert checkpoint["completed_epoch"] == 2
    assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"]["source_job_id"] == root_id
    assert not list((jobs / root_id).rglob("*-resume.json"))
    assert (jobs / run_id / "onnx/blackbox_step.onnx").is_file()
    return record["order"], jobs, repository, run_id


@pytest.fixture(scope="module")
def trained_source(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        return trained_ready_failure(tmp_path_factory.mktemp("ready-root-trained-child"), patch)


def test_delivery_failure_retains_ready_root_and_actual_trained_checkpoint(trained_source):
    order, jobs, repository, run_id = trained_source
    root_id = "pod-completed-before-network"
    before = {name: snapshot(jobs / name) for name in (run_id, root_id)}
    guard = authority.prepare_recovery(repository, run_id, order)
    assert [item["run"]["job_id"] for item in guard["records"]] == [run_id, root_id]
    assert [item["completed_epoch"] for item in guard["ordinary_recovery"]["temporal_training"]] == [2]
    assert guard["ordinary_recovery"]["temporal_pretraining_ancestor"]["source_job_id"] == root_id
    guard["recheck"]()
    assert all(snapshot(jobs / name) == files for name, files in before.items())


def deliver_trained_ready(source, run_id, *, fail_card=False):
    order, jobs, repository, parent_id = source
    guard = authority.prepare_recovery(repository, parent_id, order)
    before = {record["run"]["job_id"]: snapshot(jobs / record["run"]["job_id"]) for record in guard["records"]}
    parent = torch.load(next((jobs / parent_id / "checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)
    proposal = proposal_for(order, parent_id, run_id)
    proposal.update(root_job_id=guard["records"][-1]["run"]["job_id"], attempt=len(guard["records"]) + 1,
                    **guard["temporal_retry_fields"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    assert "s3_temporal_pretraining_claim" not in registered
    authority.require_dispatch(repository, run_id)
    root = jobs / run_id
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [(parent_id, jobs / parent_id / "stages")],
            "run_resume_sources": [(parent_id, jobs / parent_id)]})
    original, failures, delivered = Path.write_text, [], False

    def written(path, text, *args, **kwargs):
        if path == context.card_path:
            failures.append(path)
            raise OSError("synthetic repeated ready-root delivery failure")
        return original(path, text, *args, **kwargs)

    try:
        if fail_card:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(Path, "write_text", written)
                with pytest.raises(OSError, match="synthetic repeated ready-root delivery failure"):
                    DefaultJobRunner()(context)
            assert failures == [context.card_path]
        else:
            DefaultJobRunner()(context)
            assert context.card_path.is_file()
        child = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")), map_location="cpu", weights_only=True)
        assert child["completed_epoch"] == parent["completed_epoch"] == 2
        assert child["ordinary_state"]["history"] == parent["ordinary_state"]["history"]
        assert all(torch.equal(value, child["ordinary_state"]["best_state_dict"][name])
                   for name, value in parent["ordinary_state"]["best_state_dict"].items())
        assert child["s3_temporal_checkpoint"]["source_checkpoint"] == registered["s3_temporal_checkpoint_claim"]
        assert "source_pretraining" not in child["s3_temporal_checkpoint"]
        assert context.model_path.is_file()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
        delivered = not fail_card
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if delivered else "failed"})
    return order, jobs, repository, run_id


def test_third_run_recovers_actual_training_without_refitting_or_retraining(trained_source):
    deliver_trained_ready(trained_source, "ready-root-third-delivery")


def test_fourth_run_keeps_ready_root_after_repeated_delivery_failure(trained_source):
    failed = deliver_trained_ready(trained_source, "ready-root-third-failed", fail_card=True)
    deliver_trained_ready(failed, "ready-root-fourth-delivery")


@pytest.mark.parametrize("fault", ["missing_root", "missing_phase", "wrong_contract", "wrong_basis", "fake_root_checkpoint"])
def test_trained_ready_registration_keeps_complete_phase_and_real_progress(trained_source, fault):
    order, jobs, repository, source_id = trained_source
    guard = authority.prepare_recovery(repository, source_id, order)
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    proposal = proposal_for(order, source_id, "rejected-trained-ready-" + fault)
    proposal.update(root_job_id=records[-1]["run"]["job_id"], attempt=3, **guard["temporal_retry_fields"])
    if fault == "missing_root":
        records.pop()
    elif fault == "missing_phase":
        evidence.pop("temporal_pretraining_ancestor")
    elif fault == "wrong_contract":
        evidence["temporal_pretraining_ancestor"]["contract"] = "temporal-pretraining-observation-v1"
    elif fault == "wrong_basis":
        evidence["temporal_pretraining_ancestor"]["pod_stage"]["projection"]["basis_identity"] = "0" * 64
    else:
        records[-1]["run"]["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    before = {item["run"]["job_id"]: snapshot(jobs / item["run"]["job_id"]) for item in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal, authority_observations=tuple(records[1:]),
                                 ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert all(snapshot(jobs / name) == files for name, files in before.items())


@pytest.mark.parametrize("fault", ["root_manifest", "root_progress", "trained_checkpoint", "root_running"])
def test_queued_trained_ready_source_rechecks_both_generations(trained_source, fault):
    order, jobs, repository, source_id = trained_source
    guard = authority.prepare_recovery(repository, source_id, order)
    root_id = guard["records"][-1]["run"]["job_id"]
    proposal = proposal_for(order, source_id, "queued-trained-ready-" + fault)
    proposal.update(root_job_id=root_id, attempt=3, **guard["temporal_retry_fields"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    path = {"root_manifest": next((jobs / root_id / "stages").glob("*.json")),
        "root_progress": jobs / root_id / "checkpoints/in_progress/late-progress.json",
        "trained_checkpoint": next((jobs / source_id / "checkpoints/in_progress").glob("*.pt"))}.get(fault)
    saved = path.read_bytes() if path is not None and path.exists() else None
    root_run = repository.get_run(root_id)
    try:
        if path is None:
            repository.upsert_run({**root_run, "status": "running"})
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((saved or b"") + b" ")
        before = {name: snapshot(jobs / name) for name in (source_id, root_id)}
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert not (jobs / registered["job_id"]).exists()
        assert authority.FIELD not in repository.get_run(registered["job_id"])
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if path is not None:
            if saved is None:
                path.unlink()  # Only the deliberately introduced fault file.
            else:
                path.write_bytes(saved)
        repository.upsert_run(root_run)
