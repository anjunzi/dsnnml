"""A trained child must retain every earlier genuinely unstarted generation."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.s3_temporal_recovery import PRETRAINING_FIELD, TRAINING_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_pretraining_registration import proposed
from tests.service.test_temporal_repeated_pretraining import repeated_failure, reserve_next


def trained_delivery_failure(tmp_path, monkeypatch):
    source = repeated_failure(tmp_path)
    order, jobs, repository = source
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    run_id = "trained-after-two-pod-failures"
    registered = reserve_next(source, run_id)
    authority.require_dispatch(repository, run_id)
    root = jobs / run_id
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [("pending-child", jobs / "pending-child/stages")],
            "run_resume_sources": [("pending-child", jobs / "pending-child")]})
    original, failures = Path.write_text, []

    def written(path, data, *args, **kwargs):
        if path == context.card_path:
            failures.append(path)
            raise OSError("synthetic outer model-card publication failure")
        return original(path, data, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", written)
            with pytest.raises(OSError, match="synthetic outer model-card publication failure"):
                DefaultJobRunner()(context)
        assert failures == [context.card_path] and context.model_path.is_file()
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "failed"})
    checkpoint = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                            map_location="cpu", weights_only=True)
    assert checkpoint["completed_epoch"] == 2
    assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"]["source_job_id"] == "pending-child"
    assert all(snapshot(jobs / name) == files for name, files in before.items())
    return order, jobs, repository, run_id


@pytest.fixture(scope="module")
def mixed_source(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        return trained_delivery_failure(tmp_path_factory.mktemp("trained-after-two-failures"), patch)


def test_delivery_failure_retains_two_unstarted_ancestors_and_real_training(mixed_source):
    order, jobs, repository, run_id = mixed_source
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child", run_id)}
    guard = authority.prepare_recovery(repository, run_id, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [run_id, "pending-child", "source"]
    assert [report["run_id"] for report in guard["ordinary_recovery"]["temporal_training"]] == [run_id]
    assert guard["ordinary_recovery"]["temporal_training"][0]["completed_epoch"] == 2
    guard["recheck"]()
    assert all(snapshot(jobs / name) == files for name, files in before.items())


def retry_proposal(order, guard, run_id):
    parent = guard["records"][0]["run"]
    body = json.dumps({"source_job_id": parent["job_id"], "reason": "synthetic"},
                      sort_keys=True, separators=(",", ":"))
    proposal = proposed(order)
    proposal.update(job_id=run_id, source_job_id=parent["job_id"], attempt=parent["attempt"] + 1,
                    retry_request_fingerprint=hashlib.sha256(body.encode()).hexdigest(),
                    **deepcopy(guard["temporal_retry_fields"]))
    return proposal


def deliver_retry(mixed_source, run_id, *, fail_card=False):
    order, jobs, repository, parent_id = mixed_source
    guard = authority.prepare_recovery(repository, parent_id, order)
    before = {record["run"]["job_id"]: snapshot(jobs / record["run"]["job_id"]) for record in guard["records"]}
    parent = torch.load(next((jobs / parent_id / "checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)
    proposal = retry_proposal(order, guard, run_id)
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    assert registered["attempt"] == len(guard["records"]) + 1 and registered["root_job_id"] == "source"
    assert PRETRAINING_FIELD not in registered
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
    delivered = False
    try:
        if fail_card:
            original, failures = Path.write_text, []

            def written(path, data, *args, **kwargs):
                if path == context.card_path:
                    failures.append(path)
                    raise OSError("synthetic repeated model-card publication failure")
                return original(path, data, *args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(Path, "write_text", written)
                with pytest.raises(OSError, match="synthetic repeated model-card publication failure"):
                    DefaultJobRunner()(context)
            assert failures == [context.card_path]
        else:
            DefaultJobRunner()(context)
        training = json.loads(context.card_path.read_text("utf-8"))["training"]
        assert training["resumed_from_epoch"] == 2 and training["resume_source_job_id"] == parent_id
        assert "pretraining_source_job_id" not in training
        child = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                           map_location="cpu", weights_only=True)
        assert child["completed_epoch"] == parent["completed_epoch"] == 2
        assert child["ordinary_state"]["history"] == parent["ordinary_state"]["history"]
        for name, value in parent["ordinary_state"]["best_state_dict"].items():
            assert torch.equal(child["ordinary_state"]["best_state_dict"][name], value)
        assert child["s3_temporal_checkpoint"]["source_checkpoint"] == registered[TRAINING_FIELD]
        assert context.model_path.is_file()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
        delivered = not fail_card
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if delivered else "failed"})
    return order, jobs, repository, run_id


def test_fourth_run_restores_two_epochs_and_delivers_without_retraining(mixed_source):
    deliver_retry(mixed_source, "fourth-mixed-recovery")


def test_fifth_run_preserves_two_failed_phases_and_two_trained_ancestors(mixed_source):
    fourth = deliver_retry(mixed_source, "fourth-card-failed", fail_card=True)
    order, _, repository, parent_id = fourth
    guard = authority.prepare_recovery(repository, parent_id, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        parent_id, mixed_source[3], "pending-child", "source"]
    assert [report["run_id"] for report in guard["ordinary_recovery"]["temporal_training"]] == [parent_id, mixed_source[3]]
    assert all(report["completed_epoch"] == 2 for report in guard["ordinary_recovery"]["temporal_training"])
    deliver_retry(fourth, "fifth-mixed-recovery")


@pytest.mark.parametrize("fault", ["missing_middle", "missing_root", "reordered", "phase_omitted",
    "phase_wrong_root", "phase_wrong_trained", "fake_checkpoint_middle", "fake_pod_middle",
    "training_missing", "stored_phase_corrupt", "extra_phase_evidence", "stale_middle", "stale_root"])
def test_mixed_registration_rejects_incomplete_phase_partition(mixed_source, fault):
    order, jobs, repository, parent_id = mixed_source
    guard = authority.prepare_recovery(repository, parent_id, order)
    proposal = retry_proposal(order, guard, "reject-partition-" + fault)
    evidence, records = deepcopy((guard["ordinary_recovery"], guard["records"]))
    changed_run = None
    if fault == "missing_middle":
        records.pop(1)
    elif fault == "missing_root":
        records.pop()
    elif fault == "reordered":
        records[1:] = records[:0:-1]
    elif fault == "phase_omitted":
        evidence.pop("temporal_pretraining_ancestor")
    elif fault == "phase_wrong_root":
        evidence["temporal_pretraining_ancestor"] = deepcopy(records[1]["run"][PRETRAINING_FIELD])
    elif fault == "phase_wrong_trained":
        evidence["temporal_pretraining_ancestor"]["source_job_id"] = parent_id
    elif fault == "fake_checkpoint_middle":
        evidence["temporal_training"].append({**evidence["temporal_training"][0],
                                               "run_id": "pending-child", "completed_epoch": 0})
    elif fault == "fake_pod_middle":
        evidence["temporal_pod_stages"].append({**evidence["temporal_pod_stages"][0], "source_job_id": "pending-child"})
    elif fault == "training_missing":
        evidence.pop("temporal_training")
    elif fault == "stored_phase_corrupt":
        records[1]["run"][PRETRAINING_FIELD]["manifest_sha256"] = "0" * 64
    elif fault == "extra_phase_evidence":
        evidence["temporal_pretraining_ancestor"]["unproved"] = True
    else:
        changed_run = repository.get_run("pending-child" if fault == "stale_middle" else "source")
    try:
        if changed_run is not None:
            repository.upsert_run({**changed_run, "status": "running"})
        before = {name: snapshot(jobs / name) for name in ("source", "pending-child", parent_id)}
        with pytest.raises(ValueError):
            repository.reserve_retry(source=records[0], initial_run=proposal,
                authority_observations=tuple(records[1:]), ordinary_recovery=evidence)
        assert repository.get_run(proposal["job_id"]) is None and not (jobs / proposal["job_id"]).exists()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if changed_run is not None:
            repository.upsert_run(changed_run)


@pytest.mark.parametrize("fault", ["root_manifest", "middle_manifest", "root_progress", "middle_progress",
                                   "trained_checkpoint", "root_running", "middle_running"])
def test_mixed_queue_rechecks_both_failed_phases_and_trained_source(mixed_source, fault):
    order, jobs, repository, parent_id = mixed_source
    guard = authority.prepare_recovery(repository, parent_id, order)
    proposal = retry_proposal(order, guard, "queue-partition-" + fault)
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])
    ancestor = "source" if fault.startswith("root_") else "pending-child"
    changed_run, pointer, saved = None, None, None
    if fault.endswith("running"):
        changed_run = repository.get_run(ancestor)
    else:
        pointer = (next((jobs / parent_id / "checkpoints/in_progress").glob("*-resume.json"))
                   if fault == "trained_checkpoint" else jobs / ancestor / "checkpoints/in_progress/partial.tmp"
                   if fault.endswith("progress") else next((jobs / ancestor / "stages").glob("*.json")))
        saved = pointer.read_bytes() if pointer.exists() else None
    try:
        if changed_run is not None:
            repository.upsert_run({**changed_run, "status": "running"})
        else:
            pointer.parent.mkdir(parents=True, exist_ok=True)
            pointer.write_bytes(saved + b" " if saved is not None else b"synthetic unexplained progress")
        before = {name: snapshot(jobs / name) for name in ("source", "pending-child", parent_id)}
        with pytest.raises(RecoveryStopUnverifiedError):
            guard["recheck"]()
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert repository.get_run(registered["job_id"]) == registered and not (jobs / registered["job_id"]).exists()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if changed_run is not None:
            repository.upsert_run(changed_run)
        elif saved is None:
            pointer.unlink(missing_ok=True)  # Only this test's injected synthetic progress file.
        else:
            pointer.write_bytes(saved)
