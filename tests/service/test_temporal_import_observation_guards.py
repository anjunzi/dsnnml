"""Import evidence preserves bytes and cannot by itself authorize a new Run."""

import hashlib
import os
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
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_ready_retry import deliver_ready_retry


@pytest.fixture(scope="module")
def failed_import(tmp_path_factory):
    directory = tmp_path_factory.mktemp("import-observation")
    root = directory / "jobs/ready-pod-first-training"
    original = os.replace

    def replace(source, destination, *args, **kwargs):
        if Path(destination).parent == root / "stages":
            raise OSError("synthetic imported manifest publication failure")
        return original(source, destination, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "replace", replace)
        with pytest.raises(NodeExecutionError, match="synthetic imported manifest publication failure"):
            deliver_ready_retry(directory, patch)
    repository = ProductionOrderRepository(root.parent)
    return repository, root, repository.get_run_with_order(root.name)["order"]


def test_import_observation_cannot_register_without_complete_ancestor_records(failed_import):
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    observation = guard["ordinary_recovery"]["temporal_import_failure"]
    assert observation["phase"] == "pod_import_failed_before_first_training"
    assert observation["recovery_authorized"] is False
    assert "temporal_retry_fields" not in guard
    proposal = proposal_for(order, root.name, "import-observation-not-authorized")
    proposal.update(attempt=3, root_job_id=guard["records"][-1]["run"]["job_id"])
    before = {record["run"]["job_id"]: snapshot(root.parent / record["run"]["job_id"])
              for record in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            ordinary_recovery=guard["ordinary_recovery"])
    assert repository.get_run(proposal["job_id"]) is None
    assert not (root.parent / proposal["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())


@pytest.mark.parametrize("fault", ["missing", "declared", "importing", "completed", "contract", "claim",
                                  "extra", "owner_not_returned", "unexpected_child", "wrong_binding",
                                  "snapshot_missing", "snapshot_none", "snapshot_changed", "snapshot_extra", "downgrade"])
def test_import_observation_refuses_missing_or_incomplete_invocation(failed_import, fault):
    repository, root, order = failed_import
    original = repository.get_run(root.name)
    changed = deepcopy(original)
    journal = changed[authority.FIELD]
    fact = journal["temporal_import"]
    if fault == "missing":
        del journal["temporal_import"]  # A legacy empty inventory stays denied.
    elif fault in {"declared", "importing", "completed"}:
        fact["state"] = fault
    elif fault == "contract":
        fact["contract"] = "unrelated"
    elif fault == "claim":
        fact["claim_sha256"] = "0" * 64
    elif fault == "extra":
        fact["trusted"] = True
    elif fault == "owner_not_returned":
        journal["returned"] = False
    elif fault == "unexpected_child":
        journal["processes"]["untracked"] = {"state": "unknown", "role": "node"}
    elif fault == "snapshot_missing":
        del fact["failure_snapshot"]
    elif fault == "snapshot_none":
        fact["failure_snapshot"] = None
    elif fault == "snapshot_changed":
        fact["failure_snapshot"]["copy"]["size_bytes"] += 1
    elif fault == "snapshot_extra":
        fact["failure_snapshot"]["trusted"] = True
    elif fault == "downgrade":
        fact["contract"] = "temporal-ready-import-invocation-v1"
        del fact["failure_snapshot"]
    else:
        journal["binding"] = "0" * 64
    before = snapshot(root)
    try:
        # Ordinary status writes cannot alter service-owned proof. Exercise
        # real storage corruption separately, at the SQLite system seam.
        repository.upsert_run(changed)
        assert repository.get_run(root.name) == original
        _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(changed)))
        assert repository.get_run(root.name) == changed
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(repository, root.name, order)
        assert snapshot(root) == before
    finally:
        _storage_fault(root.parent, root.name, lambda run: (run.clear(), run.update(original)))


@pytest.mark.parametrize("fault", ["partial_basis", "temporary_manifest", "source_basis", "late_checkpoint",
                                  "late_network", "extra_stage", "extra_partial"])
def test_import_recheck_refuses_changed_partial_source_or_late_progress(failed_import, fault):
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    parent = root.parent / guard["records"][-1]["run"]["job_id"]
    partial = next((root / "restored").rglob("*.pt"))
    network = next(node["node_id"] for node in order["recipe_snapshot"]["nodes"]
                   if node["component"] == "LSTMBlackbox")
    paths = {
        "partial_basis": partial,
        "temporary_manifest": next((root / "stages").glob("*.tmp")),
        "source_basis": next((parent / "temporal").rglob("*.pt")),
        "late_checkpoint": root / "checkpoints/in_progress/unexplained-resume.json",
        "late_network": root / "temporal" / hashlib.sha256(network.encode()).hexdigest()[:24] / "late.pt",
        "extra_stage": root / "stages/unexplained.json",
        "extra_partial": partial.parent / "unexplained.pt",
    }
    path = paths[fault]
    original = path.read_bytes() if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes((original or b"") + b" ")
        before = snapshot(root), snapshot(parent)
        with pytest.raises(RecoveryStopUnverifiedError):
            guard["recheck"]()
        assert (snapshot(root), snapshot(parent)) == before
    finally:
        if original is None:
            path.unlink()
        else:
            path.write_bytes(original)
