"""Trained-import recovery must reject incomplete proofs and changed sources."""

import json
from copy import deepcopy

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_import_observation_guards import (  # noqa: F401
    test_import_observation_refuses_missing_or_incomplete_invocation,
)
from tests.service.test_temporal_ready_registration import proposal_for
from tests.service.test_temporal_trained_import_generations import failed_import  # noqa: F401


@pytest.fixture(scope="module")
def admitted_import(failed_import):  # noqa: F811 -- shared pytest fixture
    repository, root, order = failed_import
    guard = authority.prepare_recovery(repository, root.name, order)
    assert [r["run"]["job_id"] for r in guard["records"]] == [root.name, "source"]
    assert [r["completed_epoch"] for r in guard["ordinary_recovery"]["temporal_training"]] == [2]
    guard["recheck"]()
    return repository, root, order, guard


@pytest.mark.parametrize("when", ["admission", "queued"])
@pytest.mark.parametrize("fault", ["partial_bytes", "missing", "renamed", "root_basis",
                                  "trained_checkpoint", "late_progress", "source_running", "root_running"])
def test_trained_import_rechecks_files_and_status_before_any_execution(admitted_import, when, fault):
    repository, root, order, guard = admitted_import
    registered = None
    if when == "queued":
        proposal = proposal_for(order, root.name, "trained-queued-" + fault)
        proposal.update(root_job_id="source", attempt=3, **deepcopy(guard["temporal_retry_fields"]))
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
            authority_observations=guard["records"][1:], ordinary_recovery=guard["ordinary_recovery"])
        assert not replayed
    parent = root.parent / "source"
    partial = next((root / "restored").rglob("*.tmp"))
    stages = [json.loads(path.read_text("utf-8")) for path in (parent / "stages").glob("*.json")]
    pods = [stage for stage in stages if stage["component"] == "PODReducer"]
    assert len(pods) == 1
    basis = ArtifactRef.from_value(pods[0]["output_artifacts"]["coefficients"])
    assert basis.checksum == guard["temporal_retry_fields"]["s3_temporal_pod_claim"]["projection"]["checksum"]
    basis_path = basis.local_path()
    assert basis_path is not None
    path = alternate = original_record = None
    original_bytes = None
    try:
        if fault in {"source_running", "root_running"}:
            source_id = root.name if fault == "source_running" else parent.name
            original_record = repository.get_run(source_id)
            repository.upsert_run({**original_record, "status": "running"})
            assert repository.get_run(source_id)["status"] == "running"
        else:
            path = {"partial_bytes": partial, "missing": partial, "renamed": partial,
                "root_basis": basis_path,
                "trained_checkpoint": next((parent / "checkpoints/in_progress").glob("*.pt")),
                "late_progress": root / "checkpoints/in_progress/unexplained-resume.json"}[fault]
            original_bytes = path.read_bytes() if path.exists() else None
            path.parent.mkdir(parents=True, exist_ok=True)
            if fault == "missing":
                path.unlink()  # New synthetic evidence only; restored below.
            elif fault == "renamed":
                alternate = path.with_name(".checkpoint.pt." + "f" * 32 + ".tmp")
                assert not alternate.exists() and alternate != path
                path.rename(alternate)
            else:
                path.write_bytes((original_bytes or b"") + b" ")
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
            assert authority.FIELD not in registered
            assert not (root.parent / registered["job_id"]).exists()
    finally:
        if original_record is not None:
            repository.upsert_run(original_record)
        if alternate is not None:
            alternate.rename(path)
        if path is not None:
            if original_bytes is None:
                path.unlink()  # Remove only this deliberately introduced test fault.
            else:
                path.write_bytes(original_bytes)


@pytest.mark.parametrize("fault", ["missing_map", "empty_map", "contract", "grant", "snapshot_digest",
                                  "source_id", "extra_map", "missing_root", "fake_gap_checkpoint",
                                  "physical_source", "epoch_reset", "mixed_pretraining"])
def test_trained_import_registration_requires_exact_ancestor_mapping(admitted_import, fault):
    repository, root, order, guard = admitted_import
    records, evidence = deepcopy((guard["records"], guard["ordinary_recovery"]))
    observed = evidence["temporal_trained_imports"][root.name]
    proposal = proposal_for(order, root.name, "trained-register-" + fault)
    proposal.update(root_job_id="source", attempt=3, **deepcopy(guard["temporal_retry_fields"]))
    if fault == "missing_map":
        evidence.pop("temporal_trained_imports")
    elif fault == "empty_map":
        evidence["temporal_trained_imports"] = {}
    elif fault == "contract":
        observed["contract"] = "unrelated"
    elif fault == "grant":
        observed["recovery_authorized"] = True
    elif fault == "snapshot_digest":
        observed["failure_snapshot"]["copy"]["sha256"] = "0" * 64
    elif fault == "source_id":
        observed["source_job_id"] = "source"
    elif fault == "extra_map":
        evidence["temporal_trained_imports"]["source"] = deepcopy(observed)
    elif fault == "missing_root":
        records.pop()
    elif fault == "fake_gap_checkpoint":
        fake = deepcopy(evidence["temporal_training"][0])
        fake.update(run_id=root.name, completed_epoch=0)
        evidence["temporal_training"].insert(0, fake)
        proposal["s3_temporal_checkpoint_claim"] = deepcopy(fake)
    elif fault == "physical_source":
        proposal["s3_temporal_checkpoint_claim"]["run_id"] = root.name
    elif fault == "epoch_reset":
        proposal["s3_temporal_checkpoint_claim"]["completed_epoch"] = 0
    else:
        proposal["s3_temporal_pretraining_claim"] = deepcopy(observed)
    before = {r["run"]["job_id"]: snapshot(root.parent / r["run"]["job_id"]) for r in guard["records"]}
    with pytest.raises(ValueError):
        repository.reserve_retry(source=records[0], initial_run=proposal,
            authority_observations=records[1:], ordinary_recovery=evidence)
    assert repository.get_run(proposal["job_id"]) is None
    assert not (root.parent / proposal["job_id"]).exists()
    assert all(snapshot(root.parent / name) == files for name, files in before.items())
    assert all(repository.get_run(r["run"]["job_id"]) == r["run"] for r in guard["records"])
