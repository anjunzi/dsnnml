"""Empty-stage evidence never replaces a committed stage or owner authority."""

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
from tests.service.test_temporal_import_registration import (
    test_import_registration_refuses_conflicting_or_incomplete_observation as test_import_registration_refuses_conflicting_or_incomplete_observation,
)
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_retry import deliver_ready_retry


@pytest.fixture(scope="module")
def failed_import(tmp_path_factory):
    directory = tmp_path_factory.mktemp("empty-stage-guards")
    root = directory / "jobs/ready-pod-first-training"
    original, interrupted = Path.write_text, []

    def written(path, data, *args, **kwargs):
        if path.parent == root / "stages" and path.name.endswith(".tmp"):
            assert not interrupted and not path.exists()
            path.write_bytes(b"")
            interrupted.append(path)
            raise OSError("synthetic empty-stage guard source")
        return original(path, data, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(Path, "write_text", written)
        with pytest.raises(NodeExecutionError, match="synthetic empty-stage guard source"):
            deliver_ready_retry(directory, patch)
    assert len(interrupted) == 1 and interrupted[0].read_bytes() == b""
    repository = ProductionOrderRepository(root.parent)
    order = repository.get_run_with_order(root.name)["order"]
    guard = authority.prepare_recovery(repository, root.name, order)
    stage = guard["ordinary_recovery"]["temporal_import_failure"]["temporary_manifest"]
    assert stage["size_bytes"] == 0 and stage["name"] == interrupted[0].name
    return repository, root, order


@pytest.mark.parametrize("when", ["admission", "queued"])
@pytest.mark.parametrize("fault", ["directory", "removed", "committed_name", "late_bytes",
                                  "wrong_digest", "boolean_size", "empty_basis", "downgrade"])
def test_empty_stage_requires_unchanged_owned_temporary_evidence(failed_import, when, fault):
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    registered = None
    if when == "queued":
        proposal = proposal_for(order, root.name, "empty-stage-queued-" + fault)
        proposal.update(attempt=3, root_job_id="pod-completed-before-network")
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed
        assert authority.require_dispatch(repository, registered["job_id"])["records"] == guard["records"]
    temporary = next((root / "stages").glob("*.tmp"))
    assert temporary.read_bytes() == b""
    original_run = repository.get_run(root.name)
    basis = next((root / "restored").rglob("checkpoint.pt"))
    original_basis = basis.read_bytes()
    alternate = None
    journal_changed = fault in {"wrong_digest", "boolean_size", "downgrade"}
    try:
        changed = deepcopy(original_run)
        fact = changed[authority.FIELD]["temporal_import"]
        if fault == "wrong_digest":
            fact["failure_snapshot"]["stage"]["sha256"] = "0" * 64
        elif fault == "boolean_size":
            fact["failure_snapshot"]["stage"]["size_bytes"] = False
        elif fault == "downgrade":
            fact["contract"] = "temporal-ready-import-invocation-v1"
            del fact["failure_snapshot"]
        elif fault == "empty_basis":
            basis.write_bytes(b"")
        elif fault == "late_bytes":
            temporary.write_bytes(b" ")
        elif fault == "committed_name":
            alternate = temporary.with_name(basis.parent.name + ".json")
            assert not alternate.exists()
            temporary.rename(alternate)
        else:
            temporary.unlink()  # Only this new synthetic fixture; restored below.
            if fault == "directory":
                temporary.mkdir()
        if journal_changed:
            _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(changed)))
        before = {name: snapshot(root.parent / name) for name in (root.name, "pod-completed-before-network")}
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
        if journal_changed:
            _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(original_run)))
        if alternate is not None:
            alternate.rename(temporary)
        if fault == "directory":
            temporary.rmdir()
        if fault in {"directory", "removed", "late_bytes"}:
            temporary.write_bytes(b"")
        if fault == "empty_basis":
            basis.write_bytes(original_basis)
