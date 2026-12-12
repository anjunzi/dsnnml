"""Empty copies remain evidence, not missing files, models or retry permission."""

from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_copy_guards import (
    test_copy_recovery_refuses_changed_evidence_without_removing_it as test_copy_recovery_refuses_changed_evidence_without_removing_it,
)
from tests.service.test_temporal_copy_guards import (
    test_copy_registration_rejects_changed_or_invented_observations as test_copy_registration_rejects_changed_or_invented_observations,
)
from tests.service.test_temporal_empty_copy import empty_copy_failure
from tests.service.test_temporal_ready_registration import proposal_for


@pytest.fixture(scope="module")
def failed_copy(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        repository, root, order, temporary = empty_copy_failure(tmp_path_factory.mktemp("empty-copy-guards"), patch)
    guard = authority.prepare_recovery(repository, root.name, order)
    copied = guard["ordinary_recovery"]["temporal_import_failure"]["failure_snapshot"]["copy"]
    assert copied["size_bytes"] == 0 and copied["name"] == temporary.name
    return repository, root, order


@pytest.mark.parametrize("when", ["admission", "queued"])
@pytest.mark.parametrize("fault", ["empty_checkpoint", "missing_snapshot", "boolean_size", "directory"])
def test_empty_copy_cannot_become_unknown_or_a_complete_model(failed_copy, when, fault):
    repository, root, order = failed_copy
    guard = authority.prepare_recovery(repository, root.name, order)
    registered = None
    if when == "queued":
        proposal = proposal_for(order, root.name, "empty-queued-" + fault)
        proposal.update(attempt=3, root_job_id="pod-completed-before-network")
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed
        assert authority.require_dispatch(repository, registered["job_id"])["records"] == guard["records"]
    temporary = next((root / "restored").rglob("*.tmp"))
    assert temporary.is_file() and temporary.read_bytes() == b""
    original_run = repository.get_run(root.name)
    alternate = None
    try:
        changed = deepcopy(original_run)
        fact = changed[authority.FIELD]["temporal_import"]
        if fault == "missing_snapshot":
            fact["failure_snapshot"] = None
        elif fault == "boolean_size":
            fact["failure_snapshot"]["copy"]["size_bytes"] = False
        elif fault == "empty_checkpoint":
            alternate = temporary.with_name("checkpoint.pt")
            assert not alternate.exists()
            temporary.rename(alternate)
            fact["failure_snapshot"]["copy"]["name"] = alternate.name
        else:
            temporary.unlink()  # This newly synthesized fault is restored below.
            temporary.mkdir()
        if fault != "directory":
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
        try:
            if fault != "directory":
                _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(original_run)))
        finally:
            if alternate is not None:
                alternate.rename(temporary)
            if fault == "directory":
                temporary.rmdir()
                temporary.write_bytes(b"")
