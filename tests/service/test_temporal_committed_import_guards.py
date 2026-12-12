"""A committed imported manifest still needs immutable ancestry and authority."""

import hashlib
import json
import sqlite3
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_observation_guards import (
    test_import_observation_refuses_missing_or_incomplete_invocation as test_import_observation_refuses_missing_or_incomplete_invocation,
)
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_retry import deliver_ready_retry


@pytest.fixture(scope="module")
def failed_import(tmp_path_factory):
    directory = tmp_path_factory.mktemp("committed-import-guards")
    root = directory / "jobs/ready-pod-first-training"
    original, interrupted = sqlite3.connect, []

    class FailingIndexConnection(sqlite3.Connection):
        def execute(self, statement, parameters=(), *args, **kwargs):
            if ("INSERT INTO stage_checkpoints" in statement and parameters
                    and parameters[0] == root.name):
                path = root / "stages" / parameters[1]
                body = path.read_bytes()
                assert not interrupted and json.loads(body)["status"] == "succeeded"
                interrupted.append((path, body))
                raise sqlite3.OperationalError("synthetic committed-import guard source")
            return super().execute(statement, parameters, *args, **kwargs)

    def connect(database, *args, **kwargs):
        if Path(database).name == "checkpoint_index.sqlite3":
            assert "factory" not in kwargs
            kwargs["factory"] = FailingIndexConnection
        return original(database, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sqlite3, "connect", connect)
        with pytest.raises(NodeExecutionError, match="synthetic committed-import guard source"):
            deliver_ready_retry(directory, patch)
    assert len(interrupted) == 1 and interrupted[0][0].read_bytes() == interrupted[0][1]
    repository = ProductionOrderRepository(root.parent)
    order = repository.get_run_with_order(root.name)["order"]
    guard = authority.prepare_recovery(repository, root.name, order)
    assert guard["ordinary_recovery"]["temporal_import_failure"]["phase"] == "pod_committed_import_failed_before_first_training"
    return repository, root, order


@pytest.mark.parametrize("when", ["admission", "queued"])
@pytest.mark.parametrize("fault", ["missing", "directory", "temporary_name", "bytes", "root_basis",
                                  "request_resealed", "origin_resealed", "runtime_resealed", "empty_resealed", "empty"])
def test_committed_import_rechecks_retained_bytes_and_semantics(failed_import, when, fault):
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    registered = None
    if when == "queued":
        proposal = proposal_for(order, root.name, "committed-queued-" + fault)
        proposal.update(attempt=3, root_job_id="pod-completed-before-network")
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed
        assert authority.require_dispatch(repository, registered["job_id"])["records"] == guard["records"]
    parent = root.parent / "pod-completed-before-network"
    manifest = next((root / "stages").glob("*.json"))
    path = next((parent / "temporal").rglob("*.pt")) if fault == "root_basis" else manifest
    original_bytes, original_run = path.read_bytes(), repository.get_run(root.name)
    alternate = None
    resealed = fault.endswith("_resealed")
    try:
        if fault == "missing":
            path.unlink()  # Only this new synthetic fixture; restored below.
        elif fault == "directory":
            path.unlink()
            path.mkdir()
        elif fault == "temporary_name":
            alternate = path.with_name("." + path.name + "." + "f" * 32 + ".tmp")
            assert not alternate.exists()
            path.rename(alternate)
        elif fault in {"empty", "empty_resealed"}:
            path.write_bytes(b"")
        elif fault in {"bytes", "root_basis"}:
            path.write_bytes(original_bytes + b" ")
        else:
            value = json.loads(original_bytes)
            if fault == "request_resealed":
                value["execution_request_id"] = "unrelated:stage-1:pod"
            elif fault == "origin_resealed":
                value["cache_origin"]["temporal_pod_stage"]["manifest_sha256"] = "0" * 64
            else:
                value["execution_runtime"]["executor"] = "unrelated"
            path.write_text(json.dumps(value), encoding="utf-8")
        if resealed:
            changed = deepcopy(original_run)
            fact = changed[authority.FIELD]["temporal_import"]["failure_snapshot"]["stage"]
            changed_bytes = path.read_bytes()
            fact.update(size_bytes=len(changed_bytes), sha256=hashlib.sha256(changed_bytes).hexdigest())
            _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(changed)))
        before = {name: snapshot(root.parent / name) for name in (root.name, parent.name)}
        records = {name: repository.get_run(name) for name in before}
        with pytest.raises(RecoveryStopUnverifiedError):
            if when == "admission":
                authority.prepare_recovery(repository, root.name, order)
            else:
                authority.require_dispatch(repository, registered["job_id"])
        assert all(snapshot(root.parent / name) == files for name, files in before.items())
        assert all(repository.get_run(name) == record for name, record in records.items())
        if registered is not None:
            assert repository.get_run(registered["job_id"]) == registered
            assert not (root.parent / registered["job_id"]).exists()
    finally:
        try:
            if resealed:
                _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(original_run)))
        finally:
            if alternate is not None:
                alternate.rename(path)
            if fault == "directory":
                path.rmdir()
            path.write_bytes(original_bytes)


@pytest.mark.parametrize("fault", ["contract", "grant", "snapshot_digest", "snapshot_name", "missing_root",
                                  "root_claim", "mixed_phase", "fake_checkpoint"])
def test_committed_import_registration_requires_exact_complete_evidence(failed_import, fault):
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    observed = evidence["temporal_import_failure"]
    proposal = proposal_for(order, root.name, "committed-register-" + fault)
    proposal.update(attempt=3, root_job_id="pod-completed-before-network")
    if fault == "contract":
        observed["contract"] = "temporal-ready-copy-failure-observation-v1"
    elif fault == "grant":
        observed["recovery_authorized"] = True
    elif fault == "snapshot_digest":
        observed["failure_snapshot"]["stage"]["sha256"] = "0" * 64
    elif fault == "snapshot_name":
        observed["failure_snapshot"]["stage"]["name"] = "../unrelated.json"
    elif fault == "missing_root":
        records.pop()
    elif fault == "root_claim":
        observed["admitted_source"]["pod_stage"]["manifest_sha256"] = "0" * 64
    elif fault == "mixed_phase":
        evidence["temporal_pod_ready"] = deepcopy(observed["admitted_source"])
    else:
        proposal["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    before = {item["run"]["job_id"]: snapshot(root.parent / item["run"]["job_id"]) for item in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal,
            authority_observations=records[1:], ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (root.parent / proposal["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
