"""Authoritative recovery observations supply a pending Run, not execution permission."""

import hashlib
from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.s3_temporal_recovery import FIELD, PRETRAINING_FIELD, TRAINING_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_phase_lineage import mixed_proposal
from tests.service.test_temporal_pretraining_execution import completed_phase_retry
from tests.service.test_temporal_pretraining_registration import proposed


@pytest.fixture(scope="module")
def trained_source(tmp_path_factory):
    jobs, _, _, _ = completed_phase_retry(tmp_path_factory.mktemp("service-fields"))
    repository = ProductionOrderRepository(jobs)
    order = repository.get_run_with_order("source")["order"]
    return jobs, repository, order


def proposal_from(order, guard, name):
    value = mixed_proposal(order, guard["ordinary_recovery"], name)
    value.pop(FIELD)
    value.pop(TRAINING_FIELD)
    value.update(deepcopy(guard.get("temporal_retry_fields", {})))
    return value


def reserve(repository, guard, proposal):
    return repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        authority_observations=tuple(guard["records"][1:]), ordinary_recovery=guard["ordinary_recovery"])


def test_authoritative_fields_register_trained_retry_without_inventing_a_phase(trained_source):
    jobs, repository, order = trained_source
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = proposal_from(order, guard, "service-owned-fields")
    registered, replayed = reserve(repository, guard, proposal)
    assert not replayed and registered["status"] == "pending"
    assert registered[FIELD]["source_job_id"] == "pending-child"
    assert registered[TRAINING_FIELD]["run_id"] == "pending-child"
    assert registered[TRAINING_FIELD]["completed_epoch"] == 2
    assert PRETRAINING_FIELD not in registered
    authority.require_dispatch(repository, registered["job_id"])
    assert repository.get_run(registered["job_id"])["status"] == "pending"
    assert not (jobs / registered["job_id"]).exists()
    assert all(snapshot(jobs / name) == files for name, files in before.items())


@pytest.mark.parametrize("field", [FIELD, TRAINING_FIELD])
def test_detached_proposal_cannot_change_observed_evidence_or_grant_registration(trained_source, field):
    jobs, repository, order = trained_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    original = deepcopy(guard["ordinary_recovery"])
    guard["temporal_retry_fields"][field]["manifest_sha256"] = "0" * 64
    assert guard["ordinary_recovery"] == original
    guard["recheck"]()
    proposal = proposal_from(order, guard, "bad-" + field)
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    with pytest.raises(ValueError):
        reserve(repository, guard, proposal)
    assert repository.get_run(proposal["job_id"]) is None
    assert all(snapshot(jobs / name) == files for name, files in before.items())


def test_unstarted_source_has_no_trained_fields_and_uses_original_transaction(trained_source):
    jobs, repository, order = trained_source
    guard = authority.prepare_recovery(repository, "source", order)
    assert "temporal_retry_fields" not in guard
    proposal = proposed(order)
    proposal["job_id"] = "still-unstarted"
    registered, _ = reserve(repository, guard, proposal)
    assert registered[PRETRAINING_FIELD]["source_job_id"] == "source"
    assert FIELD not in registered and TRAINING_FIELD not in registered
    assert not (jobs / registered["job_id"]).exists()


def test_trained_fields_replay_keeps_original_pending_identity(trained_source):
    jobs, repository, order = trained_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    key = "service-temporal-replay"
    name = "retry-" + hashlib.sha256(("pending-child\0" + key).encode()).hexdigest()[:20]
    proposal = proposal_from(order, guard, name)
    proposal["retry_idempotency_key"] = key
    registered, replayed = reserve(repository, guard, proposal)
    assert not replayed
    repeated, replayed = reserve(repository, guard, proposal)
    assert replayed and repeated == registered
    assert not (jobs / name).exists()


@pytest.mark.parametrize("generation", ["source", "pending-child"])
def test_queued_trained_fields_refuse_changed_direct_or_ancestor_bytes(trained_source, generation):
    jobs, repository, order = trained_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = proposal_from(order, guard, "queue-" + generation)
    registered, _ = reserve(repository, guard, proposal)
    root = jobs / generation
    pointer = (next((root / "stages").glob("*.json")) if generation == "source"
               else next((root / "checkpoints/in_progress").glob("*-resume.json")))
    saved = pointer.read_bytes()
    try:
        pointer.write_bytes(saved + b" ")  # Fault only in this test's synthetic source.
        before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.require_dispatch(repository, registered["job_id"])
        assert repository.get_run(registered["job_id"]) == registered
        assert not (jobs / registered["job_id"]).exists()
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        pointer.write_bytes(saved)


def test_trained_fields_do_not_override_stale_run_transaction(trained_source):
    jobs, repository, order = trained_source
    guard = authority.prepare_recovery(repository, "pending-child", order)
    proposal = proposal_from(order, guard, "stale-observation")
    source = repository.get_run("pending-child")
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child")}
    try:
        repository.upsert_run({**source, "status": "running"})
        with pytest.raises(ValueError):
            reserve(repository, guard, proposal)
        assert repository.get_run(proposal["job_id"]) is None
        assert all(snapshot(jobs / name) == files for name, files in before.items())
    finally:
        repository.upsert_run(source)
