"""Bind real unstarted-phase observations without granting node execution."""

import hashlib
from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.s3_temporal_recovery import FIELD as POD_FIELD
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_s3_temporal_lineage import pending
from tests.service.test_temporal_pretraining_observation import failed_upstream

FIELD = "s3_temporal_pretraining_claim"


def proposed(order):
    value = pending(order, None)
    value.pop(POD_FIELD)
    return value


def test_registration_binds_observed_phase_without_creating_checkpoint_or_dispatch(tmp_path):
    order, jobs, repository = failed_upstream(tmp_path)
    guard = authority.prepare_recovery(repository, "source", order)
    before = snapshot(jobs / "source")
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposed(order),
        ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["status"] == "pending"
    assert registered[FIELD] == guard["ordinary_recovery"]["temporal_pretraining"]
    assert registered[FIELD]["recovery_authorized"] is False
    assert POD_FIELD not in registered and "s3_temporal_checkpoint_claim" not in registered
    assert not (jobs / "pending-child/checkpoints").exists()
    authority.require_dispatch(repository, "pending-child")  # Admission alone still executes no node.
    assert snapshot(jobs / "source") == before
    assert repository.get_run("pending-child")["status"] == "pending"


def test_phase_registration_cannot_bypass_changed_source_via_direct_begin(tmp_path):
    order, jobs, repository = failed_upstream(tmp_path)
    guard = authority.prepare_recovery(repository, "source", order)
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposed(order),
        ordinary_recovery=guard["ordinary_recovery"])
    repository.upsert_run({**registered, "status": "running"})
    pointer = next((jobs / "source/stages").glob("*.json"))
    pointer.write_bytes(pointer.read_bytes() + b" ")
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.begin(repository, "pending-child", order, "thread")
    assert authority.FIELD not in repository.get_run("pending-child")
    assert snapshot(jobs / "source") == before


@pytest.fixture(scope="module")
def observed_source(tmp_path_factory):
    return failed_upstream(tmp_path_factory.mktemp("registered-phase"))


def test_phase_claim_is_owned_by_registration_not_status_writers(observed_source):
    order, jobs, repository = observed_source
    guard = authority.prepare_recovery(repository, "source", order)
    proposal = proposed(order)
    proposal["job_id"] = "protected-child"
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        ordinary_recovery=guard["ordinary_recovery"])
    before = snapshot(jobs / "source")
    for mutation in (None, {"invented": True}):
        stale = deepcopy(registered)
        stale.pop(FIELD)
        if mutation is not None:
            stale[FIELD] = mutation
        repository.upsert_run(stale)
        assert repository.get_run("protected-child")[FIELD] == registered[FIELD]
    root = repository.get_run("source")
    repository.upsert_run({**root, FIELD: registered[FIELD]})
    assert FIELD not in repository.get_run("source")
    assert snapshot(jobs / "source") == before


@pytest.mark.parametrize("fault", ["contract", "authorized", "phase", "source", "node", "upstream", "checksum",
    "request", "binding", "digest", "extra", "missing", "supplied_claim", "pod_claim", "checkpoint_claim"])
def test_phase_registration_refuses_invalid_or_mixed_observations(observed_source, fault):
    order, jobs, repository = observed_source
    guard = authority.prepare_recovery(repository, "source", order)
    evidence = deepcopy(guard["ordinary_recovery"])
    observation = evidence["temporal_pretraining"]
    proposal = proposed(order)
    proposal["job_id"] = "rejected-child-" + fault
    if fault == "extra":
        observation["unproved"] = True
    elif fault == "missing":
        observation.pop("manifest_sha256")
    elif fault == "supplied_claim":
        proposal[FIELD] = deepcopy(observation)
    elif fault == "pod_claim":
        proposal[POD_FIELD] = None
    elif fault == "checkpoint_claim":
        proposal["s3_temporal_checkpoint_claim"] = None
    else:
        key, value = {"contract": ("contract", "unrelated-contract"), "authorized": ("recovery_authorized", 0),
            "phase": ("phase", "training_completed"), "source": ("source_job_id", "other-source"),
            "node": ("node_id", "other-node"), "upstream": ("upstream_node_id", "other-pod"),
            "checksum": ("source_checksum", "sha256:" + "0" * 64), "request": ("request_sha256", "0" * 64),
            "binding": ("authority_binding", "0" * 64), "digest": ("manifest_sha256", "invalid")}[fault]
        observation[key] = value
    before = snapshot(jobs / "source")
    with pytest.raises(ValueError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposal, ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None and snapshot(jobs / "source") == before


def test_phase_registration_replay_preserves_fixed_observation(observed_source):
    from dsnnml.service.order_repository import OrderConflictError

    order, jobs, repository = observed_source
    guard = authority.prepare_recovery(repository, "source", order)
    proposal = proposed(order)
    proposal["retry_idempotency_key"] = "synthetic-phase-replay"
    proposal["job_id"] = "retry-" + hashlib.sha256(b"source\0synthetic-phase-replay").hexdigest()[:20]
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        ordinary_recovery=guard["ordinary_recovery"])
    original = snapshot(jobs / "source")
    repeated, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        ordinary_recovery=guard["ordinary_recovery"])
    assert replayed and repeated == registered
    changed = deepcopy(guard["ordinary_recovery"])
    changed["temporal_pretraining"]["manifest_sha256"] = "0" * 64
    with pytest.raises(OrderConflictError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposal, ordinary_recovery=changed)
    assert repository.get_run(proposal["job_id"]) == registered and snapshot(jobs / "source") == original


def test_phase_registration_refuses_stale_source_transaction(observed_source):
    order, jobs, repository = observed_source
    guard = authority.prepare_recovery(repository, "source", order)
    root = repository.get_run("source")
    repository.upsert_run({**root, "status": "running"})
    proposal = proposed(order)
    proposal["job_id"] = "stale-child"
    before = snapshot(jobs / "source")
    try:
        with pytest.raises(ValueError):
            repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
                                     ordinary_recovery=guard["ordinary_recovery"])
        assert repository.get_run("stale-child") is None
        assert snapshot(jobs / "source") == before
    finally:
        repository.upsert_run(root)


def test_queued_phase_rechecks_changed_source_manifest(observed_source):
    order, jobs, repository = observed_source
    guard = authority.prepare_recovery(repository, "source", order)
    proposal = proposed(order)
    proposal["job_id"] = "queued-child"
    registered, _ = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
        ordinary_recovery=guard["ordinary_recovery"])
    pointer = next((jobs / "source/stages").glob("*.json"))
    saved = pointer.read_bytes()
    try:
        pointer.write_bytes(saved + b" ")
        before = snapshot(jobs / "source")
        with pytest.raises(RecoveryStopUnverifiedError, match="未启动阶段已变化"):
            authority.require_dispatch(repository, "queued-child")
        assert repository.get_run("queued-child") == registered and snapshot(jobs / "source") == before
    finally:
        pointer.write_bytes(saved)


def test_trained_queue_cannot_acquire_an_unrelated_pretraining_claim(tmp_path):
    from dsnnml.service.order_repository import ProductionOrderRepository
    from tests.service.test_restart_stop_fence_api import _storage_fault
    from tests.service.test_s3_temporal_lineage import completed

    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    guard = authority.prepare_recovery(repository, "source", order)
    evidence = guard["ordinary_recovery"]
    proposal = pending(order, evidence["temporal_pod_stages"][0], evidence["temporal_training"][0])
    repository.reserve_retry(source=guard["records"][0], initial_run=proposal, ordinary_recovery=evidence)
    _storage_fault(jobs, "pending-child", lambda run: run.update({FIELD: {"invented": True}}))
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.require_dispatch(repository, "pending-child")
    assert snapshot(jobs / "source") == before
