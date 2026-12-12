"""A synthetic row-restore failure must not strand the shared empty copy."""

from copy import deepcopy
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service import test_temporal_empty_copy_guards as owner


@pytest.mark.parametrize("restore_fails", [False, True])
def test_empty_copy_fixture_restores_name_even_when_row_restore_fails(tmp_path, monkeypatch, restore_fails):
    root = tmp_path / "jobs/empty-copy-child"
    parent = root.parent / "pod-completed-before-network"
    parent.mkdir(parents=True)
    temporary = root / "restored/pod/.checkpoint.pt.synthetic.tmp"
    temporary.parent.mkdir(parents=True)
    temporary.write_bytes(b"")
    alternate = temporary.with_name("checkpoint.pt")
    stored = {"job_id": root.name, authority.FIELD: {"temporal_import": {
        "failure_snapshot": {"copy": {"name": temporary.name, "size_bytes": 0}}}}}
    original_run = deepcopy(stored)
    repository = SimpleNamespace(get_run=lambda name: deepcopy(stored) if name == root.name else {"job_id": name})
    error = RuntimeError("synthetic empty-copy row restore failure")
    writes, reads = [], []

    def storage_fault(jobs, name, change):
        assert jobs == root.parent and name == root.name
        changed = deepcopy(stored)
        change(changed)
        writes.append(changed)
        if restore_fails and changed == original_run:
            raise error
        stored.clear()
        stored.update(changed)

    def prepare(*args):
        reads.append(True)
        if len(reads) == 1:
            return {}
        assert alternate.is_file() and not temporary.exists()
        raise RecoveryStopUnverifiedError("synthetic empty checkpoint refusal")

    monkeypatch.setattr(owner, "_storage_fault", storage_fault)
    monkeypatch.setattr(authority, "prepare_recovery", prepare)
    if restore_fails:
        with pytest.raises(RuntimeError) as caught:
            owner.test_empty_copy_cannot_become_unknown_or_a_complete_model(
                (repository, root, {}), "admission", "empty_checkpoint")
        assert caught.value is error
    else:
        owner.test_empty_copy_cannot_become_unknown_or_a_complete_model(
            (repository, root, {}), "admission", "empty_checkpoint")
    assert len(writes) == 2 and writes[-1] == original_run and len(reads) == 2
    assert (stored != original_run) is restore_fails  # Never claim a failed database restore succeeded.
    assert temporary.is_file() and temporary.read_bytes() == b""
    assert not alternate.exists()
