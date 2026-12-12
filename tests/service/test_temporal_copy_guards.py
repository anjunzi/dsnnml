"""Partial-copy recovery rechecks original bytes and owned facts at real seams."""

import shutil
from copy import deepcopy
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml._paths import plain_path
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_retry import deliver_ready_retry


@pytest.fixture(scope="module")
def failed_copy(tmp_path_factory):
    directory = tmp_path_factory.mktemp("copy-guards")
    root = directory / "jobs/ready-pod-first-training"
    original, interrupted = shutil.copyfile, []

    def copied(source, destination, *args, **kwargs):
        temporary = Path(destination)
        if plain_path(temporary).parent.parent == root / "restored":
            assert not interrupted
            with Path(source).open("rb") as stream:
                prefix = stream.read(64)
            temporary.write_bytes(prefix)
            interrupted.append(temporary)
            raise OSError("synthetic partial-copy guard source")
        return original(source, destination, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shutil, "copyfile", copied)
        with pytest.raises(NodeExecutionError, match="synthetic partial-copy guard source"):
            deliver_ready_retry(directory, patch)
    assert len(interrupted) == 1 and interrupted[0].stat().st_size == 64
    repository = ProductionOrderRepository(root.parent)
    order = repository.get_run_with_order(root.name)["order"]
    guard = authority.prepare_recovery(repository, root.name, order)
    assert guard["ordinary_recovery"]["temporal_import_failure"]["phase"] == "pod_copy_failed_before_first_training"
    return repository, root, order


@pytest.mark.parametrize("when", ["admission", "queued"])
@pytest.mark.parametrize("fault", ["copy_bytes", "copy_removed", "copy_name", "extra_copy", "late_stage",
                                  "late_checkpoint", "root_basis", "snapshot", "downgrade", "owner_return",
                                  "source_running", "root_running"])
def test_copy_recovery_refuses_changed_evidence_without_removing_it(failed_copy, when, fault):
    repository, root, order = failed_copy
    guard = authority.prepare_recovery(repository, root.name, order)
    assert guard["ordinary_recovery"]["temporal_import_failure"]["phase"] == "pod_copy_failed_before_first_training"
    registered = None
    if when == "queued":
        proposal = proposal_for(order, root.name, "copy-queued-" + fault)
        proposal.update(attempt=3, root_job_id="pod-completed-before-network")
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed and registered["job_id"] == proposal["job_id"]
        assert authority.require_dispatch(repository, registered["job_id"])["records"] == guard["records"]
    parent = root.parent / "pod-completed-before-network"
    partial = next((root / "restored").rglob("*.tmp"))
    path = alternate = original_run = None
    original = None
    try:
        if fault in {"snapshot", "downgrade", "owner_return", "source_running", "root_running"}:
            source_id = parent.name if fault == "root_running" else root.name
            original_run = repository.get_run(source_id)
            changed = deepcopy(original_run)
            journal = changed[authority.FIELD]
            if fault == "snapshot":
                journal["temporal_import"]["failure_snapshot"]["copy"]["sha256"] = "0" * 64
            elif fault == "downgrade":
                journal["temporal_import"]["contract"] = "temporal-ready-import-invocation-v1"
                del journal["temporal_import"]["failure_snapshot"]
            elif fault == "owner_return":
                journal["returned"] = False
            else:
                changed["status"] = "running"
            if fault in {"source_running", "root_running"}:
                repository.upsert_run(changed)
            else:
                repository.upsert_run(changed)
                assert repository.get_run(source_id) == original_run
                _storage_fault(root.parent, source_id, lambda run: (run.clear(), run.update(changed)))
            assert repository.get_run(source_id) == changed
        else:
            path = {"copy_bytes": partial, "copy_removed": partial, "copy_name": partial,
                    "extra_copy": partial.parent / "unexplained.bin",
                    "late_stage": root / "stages" / (partial.parent.name + ".json"),
                    "late_checkpoint": root / "checkpoints/in_progress/late-resume.json",
                    "root_basis": next((parent / "temporal").rglob("*.pt"))}[fault]
            original = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            if fault in {"copy_removed", "copy_name"}:
                if fault == "copy_name":
                    alternate = path.with_name(".checkpoint.pt." + "f" * 32 + ".tmp")
                    assert alternate != path and not alternate.exists()
                    alternate.write_bytes(original)
                path.unlink()  # Synthetic fault only; exact original restored below.
            else:
                path.write_bytes((original or b"") + b" ")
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
        if original_run is not None:
            _storage_fault(root.parent, original_run["job_id"], lambda run: (run.clear(), run.update(original_run)))
        if alternate is not None:
            alternate.unlink()
        if path is not None:
            if original is None:
                path.unlink()
            else:
                path.write_bytes(original)


@pytest.mark.parametrize("fault", ["source", "snapshot_digest", "snapshot_name", "grant", "missing_root",
                                  "wrong_phase", "fake_checkpoint"])
def test_copy_registration_rejects_changed_or_invented_observations(failed_copy, fault):
    repository, root, order = failed_copy
    guard = authority.prepare_recovery(repository, root.name, order)
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    observed = evidence["temporal_import_failure"]
    proposal = proposal_for(order, root.name, "copy-register-" + fault)
    proposal.update(attempt=3, root_job_id="pod-completed-before-network")
    if fault == "source":
        observed["source_job_id"] = "pod-completed-before-network"
    elif fault == "snapshot_digest":
        observed["failure_snapshot"]["copy"]["sha256"] = "0" * 64
    elif fault == "snapshot_name":
        observed["failure_snapshot"]["copy"]["name"] = ".checkpoint.pt." + "e" * 32 + ".tmp"
    elif fault == "grant":
        observed["recovery_authorized"] = True
    elif fault == "missing_root":
        records.pop()
    elif fault == "wrong_phase":
        observed["phase"] = "pod_import_failed_before_first_training"
    else:
        proposal["s3_temporal_checkpoint_claim"] = {"completed_epoch": 0}
    before = {item["run"]["job_id"]: snapshot(root.parent / item["run"]["job_id"]) for item in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal,
            authority_observations=records[1:], ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (root.parent / proposal["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
