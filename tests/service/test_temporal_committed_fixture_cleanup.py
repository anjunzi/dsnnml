"""A failing synthetic row restore must not strand a changed shared manifest."""

import hashlib
import json
from copy import deepcopy
from types import SimpleNamespace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service import test_temporal_committed_import_guards as untrained
from tests.service import test_temporal_trained_committed_guards as trained


@pytest.mark.parametrize("has_training", [False, True])
def test_committed_fixture_restores_bytes_even_when_row_restore_fails(tmp_path, monkeypatch, has_training):
    owner = trained if has_training else untrained
    root = tmp_path / "jobs/committed-child"
    parent = root.parent / "pod-completed-before-network"
    parent.mkdir(parents=True)
    manifest = root / "stages/pod.json"
    manifest.parent.mkdir(parents=True)
    original = json.dumps({"execution_request_id": "original:stage-1:pod"}).encode()
    manifest.write_bytes(original)
    stored = {"job_id": root.name, authority.FIELD: {"temporal_import": {"failure_snapshot": {"stage": {
        "name": manifest.name, "size_bytes": len(original), "sha256": hashlib.sha256(original).hexdigest()}}}}}
    original_run = deepcopy(stored)
    repository = SimpleNamespace(get_run=lambda name: deepcopy(stored) if name == root.name else {"job_id": name})
    guard = {"records": [{"run": {"job_id": name}} for name in (root.name, parent.name)]}
    error = RuntimeError("synthetic row restore failure")
    writes = []

    def storage_fault(jobs, name, change):
        assert jobs == root.parent and name == root.name
        changed = deepcopy(stored)
        change(changed)
        writes.append(changed)
        if changed == original_run:
            raise error
        stored.clear()
        stored.update(changed)

    reads = []

    def prepare(*args):
        reads.append(True)
        if not has_training and len(reads) == 1:
            return guard
        raise RecoveryStopUnverifiedError("synthetic altered source refusal")

    monkeypatch.setattr(owner, "_storage_fault", storage_fault)
    monkeypatch.setattr(authority, "prepare_recovery", prepare)
    with pytest.raises(RuntimeError) as caught:
        if has_training:
            trained.test_committed_trained_stage_refuses_mutation_at_each_original_gate(
                (repository, root, {}, guard), "admission", "request_resealed")
        else:
            untrained.test_committed_import_rechecks_retained_bytes_and_semantics(
                (repository, root, {}), "admission", "request_resealed")
    assert caught.value is error
    assert len(writes) == 2 and writes[-1] == original_run
    assert stored != original_run  # A failed database restore is not reported as success.
    assert manifest.read_bytes() == original
