"""Completed-POD phases retain the original transaction and dispatch boundaries."""

import hashlib
import json
from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_completed_pod_unstarted import completed_source
from tests.service.test_temporal_pretraining_registration import proposed


@pytest.fixture(scope="module")
def ready_source(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        return completed_source(tmp_path_factory.mktemp("ready-registration"), patch)


def proposal_for(order, source_id, target):
    proposal = proposed(order)
    proposal.update(job_id=target, source_job_id=source_id, root_job_id=source_id,
        retry_request_fingerprint=hashlib.sha256(json.dumps({"source_job_id": source_id, "reason": "synthetic"},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    return proposal


@pytest.mark.parametrize("fault", ["contract", "phase", "grant", "source", "request", "binding", "manifest",
    "projection", "checksum", "version", "extra", "missing", "mixed_phase", "supplied_claim", "fake_epoch"])
def test_ready_registration_refuses_conflicting_or_incomplete_phase(ready_source, fault):
    order, jobs, repository, source_id = ready_source
    guard = authority.prepare_recovery(repository, source_id, order)
    evidence = deepcopy(guard["ordinary_recovery"])
    observed = evidence["temporal_pod_ready"]
    proposal = proposal_for(order, source_id, "rejected-ready-" + fault)
    if fault in {"contract", "phase", "source", "request", "binding"}:
        key = {"source": "source_job_id", "request": "request_sha256", "binding": "authority_binding"}.get(fault, fault)
        observed[key] = "unrelated"
    elif fault == "grant":
        observed["recovery_authorized"] = 0
    elif fault == "manifest":
        observed["pod_stage"]["manifest_sha256"] = "invalid"
    elif fault == "projection":
        observed["pod_stage"]["projection"]["artifact_id"] = "different:pod:coefficients"
    elif fault == "checksum":
        observed["pod_stage"]["projection"]["checksum"] = "invalid"
    elif fault == "version":
        observed["pod_stage"]["projection"]["version"] = ""
    elif fault == "extra":
        observed["unproved"] = True
    elif fault == "missing":
        observed.pop("pod_stage")
    elif fault == "mixed_phase":
        evidence["temporal_pretraining"] = deepcopy(observed)
    elif fault == "supplied_claim":
        proposal["s3_temporal_pretraining_claim"] = deepcopy(observed)
    else:
        proposal["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    before = snapshot(jobs / source_id)
    with pytest.raises(ValueError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposal, ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (jobs / proposal["job_id"]).exists() and snapshot(jobs / source_id) == before


@pytest.mark.parametrize("fault", ["manifest", "progress", "status", "valid_but_different_digest"])
def test_queued_ready_phase_rechecks_source_before_begin_or_any_import(ready_source, fault):
    order, jobs, repository, source_id = ready_source
    guard = authority.prepare_recovery(repository, source_id, order)
    evidence = deepcopy(guard["ordinary_recovery"])
    if fault == "valid_but_different_digest":
        # No file I/O belongs inside reservation. Dispatch must compare even
        # well-formed but wrong phase bytes before allowing an invocation.
        evidence["temporal_pod_ready"]["pod_stage"]["manifest_sha256"] = "0" * 64
    proposal = proposal_for(order, source_id, "queued-ready-" + fault)
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal, ordinary_recovery=evidence)
    source = repository.get_run(source_id)
    pointer = next((jobs / source_id / "stages").glob("*.json"))
    original = pointer.read_bytes()
    progress = jobs / source_id / "checkpoints/in_progress/unexplained-resume.json"
    try:
        if fault == "manifest":
            pointer.write_bytes(original + b" ")
        elif fault == "progress":
            progress.parent.mkdir(parents=True, exist_ok=True)
            progress.write_bytes(b"unproved progress")
        elif fault == "status":
            repository.upsert_run({**source, "status": "running"})
        before = snapshot(jobs / source_id)
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        repository.upsert_run({**registered, "status": "running"})
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.begin(repository, registered["job_id"], order, "thread")
        assert authority.FIELD not in repository.get_run(registered["job_id"])
        assert not (jobs / registered["job_id"]).exists()
        assert snapshot(jobs / source_id) == before
    finally:
        pointer.write_bytes(original)
        if progress.exists():
            progress.unlink()  # Only the fault file created above.
        repository.upsert_run(source)


def test_registered_ready_phase_cannot_be_replaced_by_status_updates(ready_source):
    order, jobs, repository, source_id = ready_source
    guard = authority.prepare_recovery(repository, source_id, order)
    proposal = proposal_for(order, source_id, "owned-ready-phase")
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
                                             ordinary_recovery=guard["ordinary_recovery"])
    before = snapshot(jobs / source_id)
    changed = deepcopy(registered)
    changed["s3_temporal_pretraining_claim"]["pod_stage"]["manifest_sha256"] = "0" * 64
    repository.upsert_run(changed)
    assert repository.get_run(registered["job_id"])["s3_temporal_pretraining_claim"] == registered["s3_temporal_pretraining_claim"]
    authority.require_dispatch(repository, registered["job_id"])
    assert snapshot(jobs / source_id) == before
