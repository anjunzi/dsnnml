"""Trained retries retain a genuinely untrained partial-copy ancestor."""

import json
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_copy_guards import failed_copy  # noqa: F401
from tests.service.test_temporal_import_generations import run_unstarted_retry
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_trained_ancestry import deliver_trained_ready


@pytest.fixture(scope="module")
def trained_copy(failed_copy):  # noqa: F811 -- new synthetic source, never historical evidence
    repository, source, order = failed_copy
    root = source.parent / "copy-guard-trained-failed"
    original, failures = Path.write_text, []

    def written(path, text, *args, **kwargs):
        if path == root / "card.json":
            failures.append(path)
            raise OSError("synthetic trained-copy card failure")
        return original(path, text, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "write_text", written)
        with pytest.raises(OSError, match="synthetic trained-copy card failure"):
            run_unstarted_retry(failed_copy, root.name)
    assert failures == [root / "card.json"] and (root / "onnx/blackbox_step.onnx").is_file()
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        root.name, source.name, "pod-completed-before-network"]
    assert [item["completed_epoch"] for item in guard["ordinary_recovery"]["temporal_training"]] == [2]
    assert guard["ordinary_recovery"]["temporal_pretraining_ancestor"]["failure_snapshot"]["copy"]["size_bytes"] == 64
    proposal = proposal_for(order, root.name, "copy-mixed-valid-reservation")
    proposal.update(attempt=4, root_job_id="pod-completed-before-network", **guard["temporal_retry_fields"])
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["job_id"] == proposal["job_id"]
    assert authority.require_dispatch(repository, registered["job_id"])["records"] == guard["records"]
    return order, root.parent, repository, root.name


@pytest.mark.parametrize("fault", ["missing_copy", "snapshot_digest", "epoch_reset", "copy_as_trained"])
def test_trained_copy_registration_rejects_lost_or_reclassified_ancestor(trained_copy, fault):
    order, jobs, repository, source_id = trained_copy
    guard = authority.prepare_recovery(repository, source_id, order)
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    proposal = proposal_for(order, source_id, "copy-mixed-registration-" + fault)
    proposal.update(attempt=4, root_job_id="pod-completed-before-network", **guard["temporal_retry_fields"])
    if fault == "missing_copy":
        records.pop(1)
    elif fault == "snapshot_digest":
        evidence["temporal_pretraining_ancestor"]["failure_snapshot"]["copy"]["sha256"] = "0" * 64
    elif fault == "epoch_reset":
        evidence["temporal_training"][0]["completed_epoch"] = 0
    else:
        records[1]["run"]["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    before = {item["run"]["job_id"]: snapshot(jobs / item["run"]["job_id"]) for item in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal,
            authority_observations=records[1:], ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None and not (jobs / proposal["job_id"]).exists()
    assert all(snapshot(jobs / name) == files for name, files in before.items())


@pytest.mark.parametrize("when", ["queued", "final_recheck"])
@pytest.mark.parametrize("fault", ["copy_bytes", "snapshot", "late_checkpoint", "root_running"])
def test_trained_copy_rechecks_partial_evidence_after_admission(trained_copy, when, fault):
    order, jobs, repository, source_id = trained_copy
    guard = authority.prepare_recovery(repository, source_id, order)
    guard["recheck"]()
    registered = None
    if when == "queued":
        proposal = proposal_for(order, source_id, "copy-mixed-queued-" + fault)
        proposal.update(attempt=4, root_job_id="pod-completed-before-network", **guard["temporal_retry_fields"])
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed and registered["job_id"] == proposal["job_id"]
        assert authority.require_dispatch(repository, registered["job_id"])["records"] == guard["records"]
    ancestor = jobs / "ready-pod-first-training"
    original_run = path = original = None
    try:
        if fault in {"snapshot", "root_running"}:
            run_id = ancestor.name if fault == "snapshot" else "pod-completed-before-network"
            original_run = repository.get_run(run_id)
            changed = deepcopy(original_run)
            if fault == "snapshot":
                changed[authority.FIELD]["temporal_import"]["failure_snapshot"]["copy"]["sha256"] = "0" * 64
                repository.upsert_run(changed)
                assert repository.get_run(run_id) == original_run
                _storage_fault(jobs, run_id, lambda run: (run.clear(), run.update(changed)))
            else:
                changed["status"] = "running"
                repository.upsert_run(changed)
            assert repository.get_run(run_id) == changed
        else:
            path = (next((ancestor / "restored").rglob("*.tmp")) if fault == "copy_bytes"
                    else ancestor / "checkpoints/in_progress/late.pt")
            original = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((original or b"") + b" ")
        before = {item["run"]["job_id"]: snapshot(jobs / item["run"]["job_id"]) for item in guard["records"]}
        with pytest.raises(RecoveryStopUnverifiedError):
            if when == "queued":
                authority.require_dispatch(repository, registered["job_id"])
            else:
                guard["recheck"]()
        if registered is not None:
            assert repository.get_run(registered["job_id"]) == registered
            assert not (jobs / registered["job_id"]).exists()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if original_run is not None:
            _storage_fault(jobs, original_run["job_id"], lambda run: (run.clear(), run.update(original_run)))
        if path is not None:
            if original is None:
                path.unlink()  # Only this new synthetic fault, never retained task evidence.
            else:
                path.write_bytes(original)


def test_card_write_rechecks_partial_copy_ancestor_without_retraining(trained_copy, monkeypatch):
    _, jobs, repository, source_id = trained_copy
    run_id = "copy-mixed-final-card-change"
    pointer = next((jobs / "ready-pod-first-training/restored").rglob("*.tmp"))
    saved = pointer.read_bytes()
    names = [source_id, "ready-pod-first-training", "pod-completed-before-network"]
    before = {name: snapshot(jobs / name) for name in names}
    original, changed = Path.write_text, []

    def written(path, text, *args, **kwargs):
        result = original(path, text, *args, **kwargs)
        if path == jobs / run_id / "card.json" and "model_contract" in json.loads(text) and not changed:
            pointer.write_bytes(saved + b" ")
            changed.append({name: snapshot(jobs / name) for name in names})
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", written)
            with pytest.raises(RecoveryStopUnverifiedError):
                deliver_trained_ready(trained_copy, run_id)
        assert len(changed) == 1 and pointer.read_bytes() == saved + b" "
        assert all(snapshot(jobs / name) == files for name, files in changed[0].items())
        assert repository.get_run(run_id)["status"] == "failed"
        assert (jobs / run_id / "onnx/blackbox_step.onnx").is_file() and (jobs / run_id / "card.json").is_file()
        parent, child = [torch.load(next((jobs / name / "checkpoints/in_progress").glob("*.pt")),
                                   map_location="cpu", weights_only=True)["ordinary_state"]
                         for name in (source_id, run_id)]
        assert parent["completed_epoch"] == child["completed_epoch"] == 2
        assert parent["history"] == child["history"] and parent["context"] == child["context"]
        for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
            torch.testing.assert_close(child[key], parent[key], rtol=0, atol=0)
    finally:
        pointer.write_bytes(saved)  # Restore only the deliberate new fixture fault.
    assert all(snapshot(jobs / name) == files for name, files in before.items())
