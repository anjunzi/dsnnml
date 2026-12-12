"""Delivery retries retain failed imports as well as actual completed training."""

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
from tests.service.test_temporal_import_generations import run_unstarted_retry
from tests.service.test_temporal_import_observation_guards import failed_import  # noqa: F401
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_trained_ancestry import deliver_trained_ready


@pytest.fixture(scope="module")
def trained_import(failed_import):  # noqa: F811 -- shared pytest fixture
    repository, source, order = run_unstarted_retry(failed_import, "second-import-before-training", fail_import=True)
    root = source.parent / "import-trained-card-failed"
    before = {name: snapshot(source.parent / name) for name in (
        source.name, "ready-pod-first-training", "pod-completed-before-network")}
    original, failures = Path.write_text, []

    def written(path, text, *args, **kwargs):
        if path == root / "card.json":
            failures.append(path)
            raise OSError("synthetic card failure after import recovery and completed training")
        return original(path, text, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "write_text", written)
        with pytest.raises(OSError, match="synthetic card failure after import recovery"):
            run_unstarted_retry((repository, source, order), root.name)
    assert failures == [root / "card.json"]
    assert repository.get_run(root.name)["status"] == "failed"
    checkpoint = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                            map_location="cpu", weights_only=True)
    assert checkpoint["completed_epoch"] == 2
    assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"]["source_job_id"] == source.name
    assert (root / "onnx/blackbox_step.onnx").is_file()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
    return order, root.parent, repository, root.name


def test_delivery_retry_after_import_recovery_preserves_actual_training_and_all_failed_imports(trained_import):
    order, jobs, repository, source_id = trained_import
    guard = authority.prepare_recovery(repository, source_id, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [
        "import-trained-card-failed", "second-import-before-training", "ready-pod-first-training",
        "pod-completed-before-network"]
    assert [report["completed_epoch"] for report in guard["ordinary_recovery"]["temporal_training"]] == [2]
    assert guard["ordinary_recovery"]["temporal_pretraining_ancestor"]["source_job_id"] == "second-import-before-training"
    guard["recheck"]()
    _, _, _, run_id = deliver_trained_ready(trained_import, "import-trained-fifth-delivery")
    parent = torch.load(next((jobs / source_id / "checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)["ordinary_state"]
    child = torch.load(next((jobs / run_id / "checkpoints/in_progress").glob("*.pt")),
                       map_location="cpu", weights_only=True)["ordinary_state"]
    assert set(child) == set(parent)
    for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
        torch.testing.assert_close(child[key], parent[key], rtol=0, atol=0)
    for key in ("schema", "context", "completed_epoch", "history", "best_epoch", "cuda_rng_state"):
        assert child[key] == parent[key]
    card = json.loads((jobs / run_id / "card.json").read_text("utf-8"))
    assert card["training"]["resumed_from_epoch"] == 2
    assert card["training"]["resume_source_job_id"] == source_id
    assert "pretraining_source_job_id" not in card["training"]
    assert repository.get_run(run_id)["attempt"] == 5


def test_second_delivery_failure_keeps_import_suffix_and_both_real_training_records(trained_import):
    failed = deliver_trained_ready(trained_import, "import-trained-fifth-failed", fail_card=True)
    order, jobs, repository, source_id = failed
    guard = authority.prepare_recovery(repository, source_id, order)
    assert [item["run"]["job_id"] for item in guard["records"]] == [
        "import-trained-fifth-failed", "import-trained-card-failed", "second-import-before-training",
        "ready-pod-first-training", "pod-completed-before-network"]
    assert [report["completed_epoch"] for report in guard["ordinary_recovery"]["temporal_training"]] == [2, 2]
    _, _, _, run_id = deliver_trained_ready(failed, "import-trained-sixth-delivery")
    first_id = trained_import[-1]
    states = [torch.load(next((jobs / name / "checkpoints/in_progress").glob("*.pt")),
                         map_location="cpu", weights_only=True)["ordinary_state"]
              for name in (first_id, source_id, run_id)]
    for child in states[1:]:
        assert child["completed_epoch"] == 2 and child["history"] == states[0]["history"]
        assert child["context"] == states[0]["context"]
        for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
            torch.testing.assert_close(child[key], states[0][key], rtol=0, atol=0)
    card = json.loads((jobs / run_id / "card.json").read_text("utf-8"))
    assert card["training"]["resumed_from_epoch"] == 2
    assert card["training"]["resume_source_job_id"] == source_id
    assert repository.get_run(run_id)["attempt"] == 6


@pytest.mark.parametrize("fault", ["missing_phase", "missing_import", "fake_epoch", "basis", "epoch_reset",
                                  "wrong_phase_source", "import_as_trained", "caller_pretraining"])
def test_trained_import_registration_requires_complete_distinct_phases(trained_import, fault):
    order, jobs, repository, source_id = trained_import
    guard = authority.prepare_recovery(repository, source_id, order)
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    proposal = proposal_for(order, source_id, "mixed-registration-" + fault)
    proposal.update(attempt=5, root_job_id="pod-completed-before-network", **guard["temporal_retry_fields"])
    if fault == "missing_phase":
        evidence.pop("temporal_pretraining_ancestor")
    elif fault == "missing_import":
        records.pop(2)
    elif fault == "fake_epoch":
        evidence["temporal_training"].append({"completed_epoch": 0})
    elif fault == "basis":
        phase = evidence["temporal_pretraining_ancestor"]["admitted_source"]["admitted_source"]
        phase["pod_stage"]["projection"]["basis_identity"] = "0" * 64
    elif fault == "epoch_reset":
        evidence["temporal_training"][0]["completed_epoch"] = 0
    elif fault == "wrong_phase_source":
        evidence["temporal_pretraining_ancestor"]["source_job_id"] = "pod-completed-before-network"
    elif fault == "import_as_trained":
        records[1]["run"]["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    else:
        proposal["s3_temporal_pretraining_claim"] = evidence["temporal_pretraining_ancestor"]
    before = {item["run"]["job_id"]: snapshot(jobs / item["run"]["job_id"]) for item in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal,
            authority_observations=records[1:], ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (jobs / proposal["job_id"]).exists()
    assert all(snapshot(jobs / name) == files for name, files in before.items())


@pytest.mark.parametrize("fault", ["first_import_partial", "second_import_partial", "root_basis", "source_checkpoint",
                                  "late_import_checkpoint", "import_running", "trained_running", "missing_import_journal"])
def test_trained_import_dispatch_rechecks_training_and_all_unstarted_ancestors(trained_import, fault):
    order, jobs, repository, source_id = trained_import
    guard = authority.prepare_recovery(repository, source_id, order)
    proposal = proposal_for(order, source_id, "mixed-queue-" + fault)
    proposal.update(attempt=5, root_job_id="pod-completed-before-network", **guard["temporal_retry_fields"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    first = jobs / "ready-pod-first-training"
    second = jobs / "second-import-before-training"
    oldest = jobs / "pod-completed-before-network"
    original_run, path, original = None, None, None
    try:
        if fault.endswith("_running"):
            original_run = repository.get_run(source_id if fault == "trained_running" else first.name)
            repository.upsert_run({**original_run, "status": "running"})
        elif fault == "missing_import_journal":
            original_run = repository.get_run(second.name)
            changed = deepcopy(original_run)
            del changed[authority.FIELD]["temporal_import"]
            _storage_fault(jobs, second.name, lambda run: (run.clear(), run.update(changed)))
            assert repository.get_run(second.name) == changed
        else:
            path = {"first_import_partial": next((first / "restored").rglob("*.pt")),
                "second_import_partial": next((second / "restored").rglob("*.pt")),
                "root_basis": next((oldest / "temporal").rglob("*.pt")),
                "source_checkpoint": next((jobs / source_id / "checkpoints/in_progress").glob("*.pt")),
                "late_import_checkpoint": first / "checkpoints/in_progress/late-resume.json"}[fault]
            original = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((original or b"") + b" ")
        before = {item["run"]["job_id"]: snapshot(jobs / item["run"]["job_id"]) for item in guard["records"]}
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert repository.get_run(registered["job_id"]) == registered
        assert not (jobs / registered["job_id"]).exists()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        if original_run is not None:
            _storage_fault(jobs, original_run["job_id"], lambda run: (run.clear(), run.update(original_run)))
        if path is not None:
            if original is None:
                path.unlink()  # Only the deliberately introduced synthetic fault.
            else:
                path.write_bytes(original)
