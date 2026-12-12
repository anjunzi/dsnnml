"""Committed trained imports need intact bytes and actual stage identities."""

import hashlib
import json
from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_trained_committed_import import committed_import  # noqa: F401
from tests.service.test_temporal_trained_import_generations import failed_import  # noqa: F401


@pytest.fixture(scope="module")
def admitted_committed(committed_import):  # noqa: F811 -- shared synthetic fixture
    repository, root, order = committed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [r["run"]["job_id"] for r in guard["records"]] == [
        root.name, "first-trained-import-failure", "source"]
    guard["recheck"]()
    return repository, root, order, guard


@pytest.mark.parametrize("when", ["admission", "queued", "final_recheck"])
@pytest.mark.parametrize("fault", ["manifest_bytes", "request_resealed", "origin_resealed", "executor_resealed"])
def test_committed_trained_stage_refuses_mutation_at_each_original_gate(admitted_committed, when, fault):
    repository, root, order, guard = admitted_committed
    registered = None
    if when == "queued":
        proposal = proposal_for(order, root.name, "committed-trained-queued-" + fault)
        proposal.update(root_job_id="source", attempt=4, **deepcopy(guard["temporal_retry_fields"]))
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed and authority.FIELD not in registered
    original_run = repository.get_run(root.name)
    stage = original_run[authority.FIELD]["temporal_import"]["failure_snapshot"]["stage"]
    manifest = root / "stages" / stage["name"]
    original_bytes = manifest.read_bytes()
    assert hashlib.sha256(original_bytes).hexdigest() == stage["sha256"]
    resealed = fault.endswith("_resealed")
    try:
        if fault == "manifest_bytes":
            manifest.write_bytes(original_bytes + b" ")
        else:
            value = json.loads(original_bytes)
            if fault == "request_resealed":
                value["execution_request_id"] = "unrelated:stage-1:pod"
            elif fault == "origin_resealed":
                value["cache_origin"]["temporal_pod_stage"]["manifest_sha256"] = "0" * 64
            else:
                value["execution_runtime"]["executor"] = "unrelated"
            manifest.write_text(json.dumps(value), encoding="utf-8")
            changed = deepcopy(original_run)
            changed_stage = changed[authority.FIELD]["temporal_import"]["failure_snapshot"]["stage"]
            body = manifest.read_bytes()
            changed_stage.update(size_bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
            # Deliberate corruption of this new synthetic SQLite row, not a
            # service API or a way of granting authority to historical tasks.
            _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(changed)))
        before = {r["run"]["job_id"]: snapshot(root.parent / r["run"]["job_id"]) for r in guard["records"]}
        records = {name: repository.get_run(name) for name in before}
        with pytest.raises(RecoveryStopUnverifiedError):
            if when == "admission":
                authority.prepare_recovery(repository, root.name, order)
            elif when == "queued":
                authority.require_dispatch(repository, registered["job_id"])
            else:
                # Reuse the already successful observation, not a fresh guard.
                guard["recheck"]()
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
            manifest.write_bytes(original_bytes)
