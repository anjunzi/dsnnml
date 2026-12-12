"""Bind a proven failed import without losing either failed source or root."""

import json
from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.runner import DefaultJobRunner, JobContext
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_observation_guards import failed_import  # noqa: F401
from tests.service.test_temporal_ready_registration import proposal_for


def test_import_retry_registration_retains_direct_failure_and_complete_root(failed_import):  # noqa: F811 -- shared pytest fixture
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    proposal = proposal_for(order, root.name, "registered-after-import-failure")
    proposal.update(attempt=3, root_job_id=guard["records"][-1]["run"]["job_id"])
    before = {record["run"]["job_id"]: snapshot(root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["status"] == "pending"
    assert registered["source_job_id"] == root.name
    assert registered["root_job_id"] == "pod-completed-before-network" and registered["attempt"] == 3
    assert registered["s3_temporal_pretraining_claim"] == guard["ordinary_recovery"]["temporal_import_failure"]
    assert "s3_temporal_checkpoint_claim" not in registered and "s3_temporal_pod_claim" not in registered
    assert authority.FIELD not in registered and not (root.parent / registered["job_id"]).exists()
    assert repository.get_run(registered["job_id"]) == registered
    assert all(snapshot(root.parent / name) == files for name, files in before.items())


def test_registered_import_rechecks_full_source_before_dispatch(failed_import):  # noqa: F811 -- shared pytest fixture
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    proposal = proposal_for(order, root.name, "dispatch-after-import-failure")
    proposal.update(attempt=3, root_job_id=guard["records"][-1]["run"]["job_id"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    before = {record["run"]["job_id"]: snapshot(root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    dispatched = authority.require_dispatch(repository, registered["job_id"])
    assert dispatched["records"] == guard["records"]
    assert repository.get_run(registered["job_id"]) == registered
    assert not (root.parent / registered["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())


def test_import_retry_reuses_root_basis_and_trains_only_the_unstarted_network(failed_import):  # noqa: F811 -- shared pytest fixture
    repository, failed_root, order = failed_import
    guard = authority.prepare_recovery(repository, failed_root.name, order)
    proposal = proposal_for(order, failed_root.name, "import-followup")
    proposal.update(attempt=3, root_job_id=guard["records"][-1]["run"]["job_id"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    before = {record["run"]["job_id"]: snapshot(failed_root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    root = failed_root.parent / registered["job_id"]
    root.mkdir()
    repository.upsert_run({**registered, "status": "running"})
    token = authority.begin(repository, root.name, order, "thread")
    context = JobContext(job_id=root.name, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
            "order_repository": repository, "ordinary_launch_token": token,
            "stage_restore_sources": [(failed_root.name, failed_root / "stages")],
            "run_resume_sources": [(failed_root.name, failed_root)]})
    delivered = False
    try:
        DefaultJobRunner()(context)
        assert context.model_path.is_file()
        card = json.loads(context.card_path.read_text("utf-8"))
        assert card["training"]["pretraining_source_job_id"] == failed_root.name
        assert card["training"]["resumed_from_epoch"] == 0
        checkpoint = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                                map_location="cpu", weights_only=True)
        assert checkpoint["completed_epoch"] == 2
        assert checkpoint["s3_temporal_checkpoint"]["source_pretraining"] == registered["s3_temporal_pretraining_claim"]
        assert "source_checkpoint" not in checkpoint["s3_temporal_checkpoint"]
        stages = [json.loads(path.read_text("utf-8")) for path in (root / "stages").glob("*.json")]
        pod = next(stage for stage in stages if stage["component"] == "PODReducer")
        assert pod["cache_origin"]["source_job_id"] == "pod-completed-before-network"
        assert pod["cache_origin"]["temporal_pod_stage"] == registered["s3_temporal_pretraining_claim"]["admitted_source"]["pod_stage"]
        journal = repository.get_run(root.name)[authority.FIELD]
        assert journal["temporal_import"]["state"] == "completed"
        assert {entry["node_id"] for entry in journal["processes"].values()} == {"network", "decoder"}
        assert all(snapshot(root.parent / name) == files for name, files in before.items())
        delivered = True
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(root.name), "status": "succeeded" if delivered else "failed"})


@pytest.mark.parametrize("fault", ["contract", "source", "grant", "binding", "missing_root", "root_claim",
    "partial_checksum", "partial_size", "temporary_name", "temporary_digest", "extra", "mixed_phase", "caller_claim"])
def test_import_registration_refuses_conflicting_or_incomplete_observation(failed_import, fault):  # noqa: F811 -- shared pytest fixture
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    evidence = deepcopy(guard["ordinary_recovery"])
    observation = evidence["temporal_import_failure"]
    proposal = proposal_for(order, root.name, "rejected-import-" + fault)
    proposal.update(attempt=3, root_job_id=guard["records"][-1]["run"]["job_id"])
    ancestors = guard["records"][1:]
    if fault in {"contract", "source", "binding"}:
        key = {"source": "source_job_id", "binding": "authority_binding"}.get(fault, fault)
        observation[key] = "unrelated"
    elif fault == "grant":
        observation["recovery_authorized"] = 0
    elif fault == "missing_root":
        ancestors = []
    elif fault == "root_claim":
        observation["admitted_source"]["pod_stage"]["manifest_sha256"] = "0" * 64
    elif fault == "partial_checksum":
        observation["partial_basis"]["sha256"] = "0" * 64
    elif fault == "partial_size":
        observation["partial_basis"]["size_bytes"] = True
    elif fault == "temporary_name":
        observation["temporary_manifest"]["name"] = "../../source.json"
    elif fault == "temporary_digest":
        observation["temporary_manifest"]["sha256"] = "not-a-digest"
    elif fault == "extra":
        observation["trusted"] = True
    elif fault == "mixed_phase":
        evidence["temporal_pod_ready"] = deepcopy(observation["admitted_source"])
    else:
        proposal["s3_temporal_pretraining_claim"] = deepcopy(observation)
    before = {record["run"]["job_id"]: snapshot(root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=ancestors, ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (root.parent / proposal["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())


@pytest.mark.parametrize("fault", ["partial_basis", "temporary_manifest", "root_manifest", "late_checkpoint",
                                  "source_running", "root_running"])
def test_queued_import_rechecks_partial_files_root_and_terminal_states(failed_import, fault):  # noqa: F811 -- shared pytest fixture
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    proposal = proposal_for(order, root.name, "queued-import-" + fault)
    proposal.update(attempt=3, root_job_id=guard["records"][-1]["run"]["job_id"])
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
    parent = root.parent / registered["root_job_id"]
    original_run, path, original = None, None, None
    try:
        if fault.endswith("_running"):
            original_run = repository.get_run(root.name if fault == "source_running" else parent.name)
            repository.upsert_run({**original_run, "status": "running"})
        else:
            path = {"partial_basis": next((root / "restored").rglob("*.pt")),
                    "temporary_manifest": next((root / "stages").glob("*.tmp")),
                    "root_manifest": next((parent / "stages").glob("*.json")),
                    "late_checkpoint": root / "checkpoints/in_progress/late-resume.json"}[fault]
            original = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((original or b"") + b" ")
        before = snapshot(root), snapshot(parent)
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert repository.get_run(registered["job_id"]) == registered
        assert not (root.parent / registered["job_id"]).exists()
        assert (snapshot(root), snapshot(parent)) == before
    finally:
        if original_run is not None:
            repository.upsert_run(original_run)
        if path is not None:
            if original is None:
                path.unlink()
            else:
                path.write_bytes(original)
