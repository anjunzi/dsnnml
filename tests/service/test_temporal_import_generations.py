"""Consecutive failed imports retain every unstarted Run and the original basis."""

import json
import os
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_observation_guards import failed_import  # noqa: F401
from tests.service.test_temporal_ready_registration import proposal_for


def run_unstarted_retry(source, run_id, *, fail_import=False):
    repository, source_root, order = source
    guard = authority.prepare_recovery(repository, source_root.name, order)
    before = {record["run"]["job_id"]: snapshot(source_root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    proposal = proposal_for(order, source_root.name, run_id)
    proposal.update(attempt=len(guard["records"]) + 1, root_job_id=guard["records"][-1]["run"]["job_id"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    authority.require_dispatch(repository, run_id)
    root = source_root.parent / run_id
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [(source_root.name, source_root / "stages")],
            "run_resume_sources": [(source_root.name, source_root)]})
    original, failures, delivered = os.replace, [], False

    def replace(source, destination, *args, **kwargs):
        if Path(destination).parent == root / "stages":
            failures.append(Path(destination))
            raise OSError("synthetic repeated imported manifest publication failure")
        return original(source, destination, *args, **kwargs)

    try:
        if fail_import:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(os, "replace", replace)
                with pytest.raises(NodeExecutionError, match="synthetic repeated imported manifest publication failure"):
                    DefaultJobRunner()(context)
            assert len(failures) == 1
            assert not list((root / "checkpoints/in_progress").glob("*"))
            assert not list((root / "stages").glob("*.json"))
            assert not context.card_path.exists() and not context.model_path.exists()
            assert repository.get_run(run_id)[authority.FIELD]["processes"] == {}
        else:
            DefaultJobRunner()(context)
            card = json.loads(context.card_path.read_text("utf-8"))
            assert card["training"]["pretraining_source_job_id"] == source_root.name
            assert card["training"]["resumed_from_epoch"] == 0
            checkpoint = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                                    map_location="cpu", weights_only=True)
            assert checkpoint["completed_epoch"] == 2
            assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"] == registered["s3_temporal_pretraining_claim"]
            assert "source_checkpoint" not in checkpoint["s3_temporal_checkpoint"]
            stages = [json.loads(path.read_text("utf-8")) for path in (root / "stages").glob("*.json")]
            pod = next(stage for stage in stages if stage["component"] == "PODReducer")
            assert pod["cache_origin"]["source_job_id"] == "pod-completed-before-network"
            journal = repository.get_run(run_id)[authority.FIELD]
            assert journal["temporal_import"]["state"] == "completed"
            assert {entry["node_id"] for entry in journal["processes"].values()} == {"network", "decoder"}
            assert context.model_path.is_file()
            delivered = True
        assert all(snapshot(root.parent / name) == files for name, files in before.items())
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "succeeded" if delivered else "failed"})
    return repository, root, order


@pytest.fixture(scope="module")
def repeated_import(failed_import):  # noqa: F811 -- shared pytest fixture
    return run_unstarted_retry(failed_import, "second-import-failed", fail_import=True)


def test_consecutive_import_failures_recover_without_losing_either_failed_run(repeated_import):
    repository, root, order = repeated_import
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        "second-import-failed", "ready-pod-first-training", "pod-completed-before-network"]
    phase = guard["ordinary_recovery"]["temporal_import_failure"]
    assert phase["source_job_id"] == "second-import-failed"
    assert phase["admitted_source"]["source_job_id"] == "ready-pod-first-training"
    assert phase["admitted_source"]["admitted_source"]["source_job_id"] == "pod-completed-before-network"
    assert "temporal_retry_fields" not in guard
    guard["recheck"]()
    _, delivered, _ = run_unstarted_retry(repeated_import, "two-import-failures-first-training")
    run = repository.get_run(delivered.name)
    assert run["status"] == "succeeded" and run["attempt"] == 4
    assert run["source_job_id"] == "second-import-failed"
    assert run["s3_temporal_pretraining_claim"] == phase


def test_third_import_failure_keeps_all_four_ancestors_before_first_training(repeated_import):
    failed = run_unstarted_retry(repeated_import, "third-import-failed", fail_import=True)
    repository, root, order = failed
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [item["run"]["job_id"] for item in guard["records"]] == [
        "third-import-failed", "second-import-failed", "ready-pod-first-training", "pod-completed-before-network"]
    _, delivered, _ = run_unstarted_retry(failed, "three-import-failures-first-training")
    run = repository.get_run(delivered.name)
    assert run["attempt"] == 5 and run["source_job_id"] == "third-import-failed"
    assert run["status"] == "succeeded"


@pytest.mark.parametrize("fault", ["missing_middle", "wrong_attempt", "missing_phase", "nested_digest",
                                  "nested_grant", "fake_checkpoint"])
def test_repeated_import_registration_rejects_lost_or_changed_ancestors(repeated_import, fault):
    repository, root, order = repeated_import
    guard = authority.prepare_recovery(repository, root.name, order)
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    proposal = proposal_for(order, root.name, "repeated-registration-" + fault)
    proposal.update(attempt=4, root_job_id="pod-completed-before-network")
    if fault == "missing_middle":
        records.pop(1)
    elif fault == "wrong_attempt":
        records[1]["run"]["attempt"] = 1
    elif fault == "missing_phase":
        records[1]["run"].pop("s3_temporal_pretraining_claim")
    elif fault == "nested_digest":
        evidence["temporal_import_failure"]["admitted_source"]["partial_basis"]["sha256"] = "0" * 64
    elif fault == "nested_grant":
        evidence["temporal_import_failure"]["admitted_source"]["recovery_authorized"] = True
    else:
        proposal["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    before = {record["run"]["job_id"]: snapshot(root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal,
            authority_observations=records[1:], ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (root.parent / proposal["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())


@pytest.mark.parametrize("fault", ["middle_partial", "middle_temporary", "middle_late_checkpoint", "root_basis",
                                  "middle_running", "root_running", "middle_invocation", "middle_binding"])
def test_repeated_import_dispatch_rechecks_each_failed_ancestor(repeated_import, fault):
    repository, root, order = repeated_import
    guard = authority.prepare_recovery(repository, root.name, order)
    proposal = proposal_for(order, root.name, "repeated-queue-" + fault)
    proposal.update(attempt=4, root_job_id="pod-completed-before-network")
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    middle = root.parent / "ready-pod-first-training"
    oldest = root.parent / "pod-completed-before-network"
    original_run, path, original = None, None, None
    try:
        if fault.endswith("_running"):
            original_run = repository.get_run(oldest.name if fault == "root_running" else middle.name)
            repository.upsert_run({**original_run, "status": "running"})
        elif fault in {"middle_invocation", "middle_binding"}:
            original_run = repository.get_run(middle.name)
            changed = deepcopy(original_run)
            journal = changed[authority.FIELD]
            if fault == "middle_invocation":
                del journal["temporal_import"]
            else:
                journal["binding"] = "0" * 64
            _storage_fault(root.parent, middle.name, lambda run: (run.clear(), run.update(changed)))
            assert repository.get_run(middle.name) == changed
        else:
            path = {"middle_partial": next((middle / "restored").rglob("*.pt")),
                "middle_temporary": next((middle / "stages").glob("*.tmp")),
                "middle_late_checkpoint": middle / "checkpoints/in_progress/late-resume.json",
                "root_basis": next((oldest / "temporal").rglob("*.pt"))}[fault]
            original = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((original or b"") + b" ")
        before = {record["run"]["job_id"]: snapshot(root.parent / record["run"]["job_id"])
                  for record in guard["records"]}
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert repository.get_run(registered["job_id"]) == registered
        assert not (root.parent / registered["job_id"]).exists()
        assert all(snapshot(root.parent / name) == files for name, files in before.items())
    finally:
        if original_run is not None:
            _storage_fault(root.parent, original_run["job_id"], lambda run: (run.clear(), run.update(original_run)))
        if path is not None:
            if original is None:
                path.unlink()  # Only the deliberately introduced synthetic fault.
            else:
                path.write_bytes(original)
