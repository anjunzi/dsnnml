"""Training observations at existing ordinary supervision/Run transaction seams."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_s3_temporal_lineage import completed, pending


def recorded_chain(tmp_path):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.node_worker import NodeProcessExecutor
    from dsnnml.service.runner import build_production_node_runner_registry
    from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD, context_for
    from dsnnml.service.stage_manifest import StageManifestStore

    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    source_id, preserved = "source", {"source": snapshot(jobs / "source")}
    for number, name in enumerate(("middle", "final"), start=2):
        guard = authority.prepare_recovery(repository, source_id, order)
        evidence = guard["ordinary_recovery"]
        proposed = pending(order, evidence["temporal_pod_stages"][0], evidence["temporal_training"][0])
        body = json.dumps({"source_job_id": source_id, "reason": "synthetic"}, sort_keys=True, separators=(",", ":"))
        proposed.update(job_id=name, source_job_id=source_id, attempt=number,
                        retry_request_fingerprint=hashlib.sha256(body.encode()).hexdigest())
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposed,
            authority_observations=tuple(guard["records"][1:]), ordinary_recovery=evidence)
        assert not replayed
        authority.require_dispatch(repository, name)
        repository.upsert_run({**registered, "status": "running"})
        token = authority.begin(repository, name, order, "thread")
        workspace = jobs / name
        workspace.mkdir(exist_ok=True)
        pod_context = context_for(order, jobs, name, source_claim=registered[TRAINING_FIELD])
        pod_context = replace(pod_context, runtime=replace(pod_context.runtime, metadata={
            **pod_context.runtime.metadata, "resume_source_run_id": source_id,
            "ordinary_launch_token": token, "executor": "node_process"}))
        store = StageManifestStore(workspace / "stages", restore_sources=[(source_id, jobs / source_id / "stages")])
        pod = store.restore(pod_context)
        assert pod is not None
        assert repository.get_run(name)[authority.FIELD]["temporal_import"]["state"] == "completed"
        network = context_for(order, jobs, name, component="LSTMBlackbox",
            upstream=pod.output_artifacts["coefficients"], source_claim=registered[TRAINING_FIELD])
        request = NodeExecutionRequest(request_id=f"{name}:{network.stage_id}:{network.node_id}",
            envelope=network.envelope, runtime=replace(network.runtime, metadata={
                **network.runtime.metadata, "resume_source_run_id": source_id,
                "ordinary_launch_token": token, "executor": "node_process"}))
        result = NodeProcessExecutor(timeout_seconds=30).execute(build_production_node_runner_registry("LSTMBlackbox"),
            request, observer=store)
        progress = result.output_artifacts["predicted_coefficients"].metadata["ordinary_progress"]
        assert progress["resumed_from_epoch"] == 2 and progress["resume_source_job_id"] == source_id
        authority.returned(token)
        repository.upsert_run({**repository.get_run(name), "status": "failed"})
        final = authority.prepare_recovery(repository, name, order)
        assert len(final["ordinary_recovery"]["temporal_training"]) == number
        assert all(snapshot(jobs / key) == files for key, files in preserved.items())
        preserved[name] = snapshot(workspace)
        source_id = name
    return order, jobs, repository


def test_three_recorded_runs_bind_actual_checkpoint_provenance(tmp_path):
    order, _, repository = recorded_chain(tmp_path)
    assert repository.get_run_with_order("final")["order"] == order
    assert repository.get_run("final")["source_job_id"] == "middle"


def test_stopped_temporal_source_cannot_use_pod_to_hide_missing_training_progress(tmp_path):
    order, jobs, _ = completed(tmp_path, supervised=True)
    progress = jobs / "source/checkpoints/in_progress"
    pointer = next(progress.glob("*-resume.json"))
    path = progress / json.loads(pointer.read_text("utf-8"))["checkpoint_file"]
    path.unlink()  # Only this newly generated synthetic checkpoint.
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)
    assert snapshot(jobs / "source") == before


@pytest.fixture(scope="module")
def stopped_source(tmp_path_factory):
    order, jobs, _ = completed(tmp_path_factory.mktemp("checkpoint-observation"), supervised=True)
    repository = ProductionOrderRepository(jobs)
    return order, jobs, repository, authority.prepare_recovery(repository, "source", order)


@pytest.mark.parametrize("fault", ["missing", "extra", "claim_missing", "claim_changed", "run_id", "training_id",
    "node_id", "contract", "source_identity", "basis_identity", "request_sha256", "checkpoint_file",
    "completed_epoch", "completed_batches", "recovery_authorized"])
def test_incomplete_or_invalid_checkpoint_observation_cannot_register(stopped_source, fault):
    from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD

    order, jobs, repository, guard = stopped_source
    evidence = deepcopy(guard["ordinary_recovery"])
    report = evidence["temporal_training"][0]
    proposed = pending(order, evidence["temporal_pod_stages"][0], report)
    if fault == "missing":
        evidence.pop("temporal_training")
    elif fault == "extra":
        evidence["temporal_training"].append(deepcopy(report))
    elif fault == "claim_missing":
        proposed.pop(TRAINING_FIELD)
    elif fault == "claim_changed":
        proposed[TRAINING_FIELD]["manifest_sha256"] = "0" * 64
    else:
        report[fault] = ({"source_identity": "0" * 64, "basis_identity": "0" * 64,
            "checkpoint_file": "../foreign.pt", "completed_epoch": True, "completed_batches": -1,
            "recovery_authorized": 0}.get(fault, "foreign"))
        proposed[TRAINING_FIELD] = deepcopy(report)
    before = snapshot(jobs / "source")
    with pytest.raises(ValueError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposed, ordinary_recovery=evidence)
    assert repository.get_run("pending-child") is None
    assert snapshot(jobs / "source") == before


@pytest.mark.parametrize("fault", ["pointer_changed", "payload_missing"])
def test_queued_checkpoint_change_is_rejected_with_unchanged_pod(tmp_path, fault):
    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    guard = authority.prepare_recovery(repository, "source", order)
    evidence = guard["ordinary_recovery"]
    proposed = pending(order, evidence["temporal_pod_stages"][0], evidence["temporal_training"][0])
    repository.reserve_retry(source=guard["records"][0], initial_run=proposed, ordinary_recovery=evidence)
    pointer = next((jobs / "source/checkpoints/in_progress").glob("*-resume.json"))
    if fault == "pointer_changed":
        pointer.write_bytes(pointer.read_bytes() + b" ")
    else:
        (pointer.parent / json.loads(pointer.read_text("utf-8"))["checkpoint_file"]).unlink()
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.require_dispatch(repository, "pending-child")
    with pytest.raises(RecoveryStopUnverifiedError):
        guard["recheck"]()
    assert repository.get_run("pending-child")["status"] == "pending"
    assert snapshot(jobs / "source") == before


def test_checkpoint_observation_is_transactionally_fixed_and_status_protected(tmp_path):
    from dsnnml.service.s3_temporal_recovery import TRAINING_FIELD

    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    before = snapshot(jobs / "source")
    guard = authority.prepare_recovery(repository, "source", order)
    observed = guard["ordinary_recovery"]["temporal_training"][0]
    assert observed["completed_epoch"] == 2 and observed["recovery_authorized"] is False
    proposed = pending(order, guard["ordinary_recovery"]["temporal_pod_stages"][0])
    proposed[TRAINING_FIELD] = observed
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposed,
        ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered[TRAINING_FIELD] == observed
    for fault in (None, {"forged": True}):
        stale = deepcopy(registered)
        stale.pop(TRAINING_FIELD)
        if fault is not None:
            stale[TRAINING_FIELD] = fault
        repository.upsert_run(stale)
        assert repository.get_run("pending-child")[TRAINING_FIELD] == observed
    assert snapshot(jobs / "source") == before
