"""Same-grid stage/Run observations; these do not substitute for stop proof."""

import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest

from dsnnml.service.runner import build_production_node_runner_registry
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_execution import source


def completed(tmp_path, *, supervised=False):
    from dsnnml.service.s3_temporal_recovery import context_for

    sample = Path(__file__).resolve().parents[2] / "sample_data/minimal_same_grid_temporal/production_order.local.json"
    order = json.loads(sample.read_text("utf-8"))
    order.update(order_id="synthetic-temporal-order", initialization_policy="fresh",
                 s3_input_binding={"contract": "internal-stage-observation-only"})
    order["data_bindings"]["pod.snapshots"] = source(tmp_path).to_dict()
    root = tmp_path / "jobs/source"
    root.mkdir(parents=True)
    context = context_for(order, root.parent, "source")
    record = {"order": deepcopy(order), "run": dict(job_id="source", order_id=order["order_id"],
        status="pending", source_job_id="", root_job_id="source", attempt=1, device="cpu", execution_mode="thread",
        delivery_options={})}
    registry = build_production_node_runner_registry("PODReducer")
    if supervised:
        from dsnnml.service import ordinary_process_authority as authority
        from dsnnml.service.node_runner import NodeExecutionRequest
        from dsnnml.service.node_worker import NodeProcessExecutor
        from dsnnml.service.order_repository import ProductionOrderRepository

        repository = ProductionOrderRepository(root.parent)
        repository.reserve(order=order, job_id="source", initial_run=record["run"],
                           request_fingerprint="new-synthetic-source", idempotency_key=None)
        repository.upsert_run({**record["run"], "status": "running"})
        token = authority.begin(repository, "source", order, "thread")
        try:
            request = NodeExecutionRequest(request_id=f"source:{context.stage_id}:{context.node_id}",
                envelope=context.envelope, runtime=replace(context.runtime, metadata={
                    **context.runtime.metadata, "ordinary_launch_token": token, "executor": "node_process"}))
            pod = NodeProcessExecutor(timeout_seconds=30).execute(registry, request, observer=StageManifestStore(root / "stages"))
            network = context_for(order, root.parent, "source", component="LSTMBlackbox",
                                  upstream=pod.output_artifacts["coefficients"])
            network_request = NodeExecutionRequest(request_id=f"source:{network.stage_id}:{network.node_id}",
                envelope=network.envelope, runtime=replace(network.runtime, metadata={
                    **network.runtime.metadata, "ordinary_launch_token": token, "executor": "node_process"}))
            NodeProcessExecutor(timeout_seconds=30).execute(build_production_node_runner_registry("LSTMBlackbox"),
                network_request, observer=StageManifestStore(root / "stages"))
        finally:
            authority.returned(token)
            repository.upsert_run({**repository.get_run("source"), "status": "failed"})
        record = repository.get_run_with_order("source")
    else:
        registry.execute_envelope(context.envelope, runtime=context.runtime, observer=StageManifestStore(root / "stages"))
        record["run"]["status"] = "failed"
    return order, root.parent, [record]


def test_root_stage_observation_matches_order_without_granting_recovery(tmp_path):
    from dsnnml.service.s3_temporal_recovery import prepare_lineage

    order, jobs, records = completed(tmp_path)
    before = snapshot(jobs)
    observed = prepare_lineage(order, jobs, records)
    assert observed["recovery_authorized"] is False
    assert len(observed["pod_stages"]) == 1
    assert observed["pod_stages"][0]["projection"]["artifact_id"] == "source:pod:coefficients"
    assert snapshot(jobs) == before


def pod_manifest(jobs):
    """Target the POD stage, independently of filesystem enumeration order."""
    matches = []
    for path in (jobs / "source/stages").glob("*.json"):
        value = json.loads(path.read_text("utf-8"))
        if value.get("component") == "PODReducer" and value.get("node_id") == "pod":
            matches.append(path)
    assert len(matches) == 1, "synthetic source must contain exactly one POD stage"
    return matches[0]


def test_stopped_ordinary_source_still_rejects_missing_direct_pod(tmp_path):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    from dsnnml.service.order_repository import ProductionOrderRepository

    order, jobs, _ = completed(tmp_path, supervised=True)
    pod_manifest(jobs).unlink()
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)
    assert snapshot(jobs / "source") == before


def lineage(tmp_path):
    from dsnnml.service.s3_temporal_recovery import FIELD, context_for, prepare_lineage

    order, jobs, records = completed(tmp_path)
    for name in ("middle", "final"):
        observed = prepare_lineage(order, jobs, records)["pod_stages"][0]
        parent = records[0]["run"]["job_id"]
        (jobs / name).mkdir()
        context = context_for(order, jobs, name)
        context = replace(context, runtime=replace(context.runtime, metadata={
            **context.runtime.metadata, "resume_source_run_id": parent}))
        store = StageManifestStore(jobs / name / "stages", restore_sources=[(parent, jobs / parent / "stages")])
        assert store.restore(context) is not None
        records.insert(0, {"order": deepcopy(order), "run": dict(job_id=name, order_id=order["order_id"],
            status="failed", source_job_id=parent, root_job_id="source", attempt=len(records) + 1,
            device="cpu", execution_mode="thread", **{FIELD: observed})})
    return order, jobs, records


def test_three_generations_reject_changed_admitted_parent_observation(tmp_path):
    from dsnnml.service.s3_temporal_recovery import FIELD, prepare_lineage

    order, jobs, records = lineage(tmp_path)
    before = snapshot(jobs)
    records[0]["run"][FIELD]["manifest_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        prepare_lineage(order, jobs, records)
    assert snapshot(jobs) == before


def pending(order, claim, training=None):
    from dsnnml.service.s3_temporal_recovery import FIELD, TRAINING_FIELD

    body = json.dumps({"source_job_id": "source", "reason": "synthetic"}, sort_keys=True, separators=(",", ":"))
    return dict(job_id="pending-child", order_id=order["order_id"], status="pending", source_job_id="source",
        root_job_id="source", attempt=2, device="cpu", execution_mode="thread", delivery_options={},
        retry_reason="synthetic", retry_idempotency_key="", retry_request_fingerprint=hashlib.sha256(body.encode()).hexdigest(),
        **{FIELD: deepcopy(claim)}, **({TRAINING_FIELD: deepcopy(training)} if training is not None else {}))


def test_pending_registration_preserves_pod_claim_against_status_writers(tmp_path):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_temporal_recovery import FIELD

    order, jobs, _ = completed(tmp_path, supervised=True)
    before = snapshot(jobs / "source")
    repository = ProductionOrderRepository(jobs)
    guard = authority.prepare_recovery(repository, "source", order)
    proposed = pending(order, guard["ordinary_recovery"]["temporal_pod_stages"][0],
                       guard["ordinary_recovery"]["temporal_training"][0])
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposed,
        ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered[FIELD] == proposed[FIELD]
    authority.require_dispatch(repository, "pending-child")
    for mutation in ({"invented": True}, None):
        stale = deepcopy(registered)
        stale.pop(FIELD)
        if mutation is not None:
            stale[FIELD] = mutation
        repository.upsert_run(stale)
        assert repository.get_run("pending-child")[FIELD] == proposed[FIELD]
    # This is a pending registration, not an execution or checkpoint grant.
    assert repository.get_run("pending-child")["status"] == "pending"
    assert snapshot(jobs / "source") == before


@pytest.mark.parametrize("fault", ["source_changed", "claim_missing", "claim_changed", "evidence_missing"])
def test_registration_refuses_changed_source_or_missing_pod_evidence(tmp_path, fault):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_temporal_recovery import FIELD

    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    guard = authority.prepare_recovery(repository, "source", order)
    proposed = pending(order, guard["ordinary_recovery"]["temporal_pod_stages"][0],
                       guard["ordinary_recovery"]["temporal_training"][0])
    evidence = deepcopy(guard["ordinary_recovery"])
    if fault == "source_changed":
        repository.upsert_run({**repository.get_run("source"), "status": "running"})
    elif fault == "claim_missing":
        proposed.pop(FIELD)
    elif fault == "claim_changed":
        proposed[FIELD]["manifest_sha256"] = "0" * 64
    else:
        evidence.pop("temporal_pod_stages")
    before = snapshot(jobs / "source")
    with pytest.raises(ValueError):
        repository.reserve_retry(source=guard["records"][0], initial_run=proposed, ordinary_recovery=evidence)
    assert repository.get_run("pending-child") is None
    assert snapshot(jobs / "source") == before


def test_final_source_observation_recheck_rejects_late_manifest_change(tmp_path):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    from dsnnml.service.order_repository import ProductionOrderRepository

    order, jobs, _ = completed(tmp_path, supervised=True)
    guard = authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)
    path = pod_manifest(jobs)
    path.write_bytes(path.read_bytes() + b" ")
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        guard["recheck"]()
    assert snapshot(jobs / "source") == before


@pytest.fixture(scope="module")
def completed_chain(tmp_path_factory):
    return lineage(tmp_path_factory.mktemp("temporal-chain"))


def test_all_three_direct_observations_preserve_root_projection(completed_chain):
    from dsnnml.service.s3_temporal_recovery import prepare_lineage

    order, jobs, records = completed_chain
    before = snapshot(jobs)
    observed = prepare_lineage(order, jobs, records)
    assert observed["recovery_authorized"] is False
    assert [stage["source_job_id"] for stage in observed["pod_stages"]] == ["final", "middle", "source"]
    assert {stage["projection"]["artifact_id"] for stage in observed["pod_stages"]} == {"source:pod:coefficients"}
    assert snapshot(jobs) == before


@pytest.mark.parametrize("fault", ["missing_parent", "duplicate", "order", "root", "attempt", "parent",
    "status", "device", "mode", "missing_claim", "root_claim", "claim_type", "claim_projection"])
def test_invalid_ancestor_observations_are_read_only_rejections(completed_chain, fault):
    from dsnnml.service.s3_temporal_recovery import FIELD, prepare_lineage

    order, jobs, saved = completed_chain
    records = deepcopy(saved)
    current = records[0]["run"]
    if fault == "missing_parent":
        records.pop(1)
    elif fault == "duplicate":
        records[1] = records[0]
    elif fault == "order":
        records[1]["order"]["name"] = "changed"
    elif fault == "missing_claim":
        current.pop(FIELD)
    elif fault == "root_claim":
        records[-1]["run"][FIELD] = None
    elif fault == "claim_type":
        current[FIELD]["manifest_sha256"] = 1
    elif fault == "claim_projection":
        current[FIELD]["projection"]["artifact_id"] = "foreign:pod:coefficients"
    else:
        field, value = {"root": ("root_job_id", "foreign"), "attempt": ("attempt", True),
            "parent": ("source_job_id", "source"), "status": ("status", "running"),
            "device": ("device", "cuda:0"), "mode": ("execution_mode", "unknown")}[fault]
        current[field] = value
    before = snapshot(jobs)
    with pytest.raises(ValueError):
        prepare_lineage(order, jobs, records)
    assert snapshot(jobs) == before


def test_queued_source_manifest_change_is_refused_before_dispatch(tmp_path):
    from dsnnml.service import ordinary_process_authority as authority
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    from dsnnml.service.order_repository import ProductionOrderRepository

    order, jobs, _ = completed(tmp_path, supervised=True)
    repository = ProductionOrderRepository(jobs)
    guard = authority.prepare_recovery(repository, "source", order)
    proposed = pending(order, guard["ordinary_recovery"]["temporal_pod_stages"][0],
                       guard["ordinary_recovery"]["temporal_training"][0])
    repository.reserve_retry(source=guard["records"][0], initial_run=proposed,
                             ordinary_recovery=guard["ordinary_recovery"])
    path = pod_manifest(jobs)
    path.write_bytes(path.read_bytes() + b" ")
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.require_dispatch(repository, "pending-child")
    assert snapshot(jobs / "source") == before
    assert repository.get_run("pending-child")["status"] == "pending"


def test_observation_uses_original_http_runner_stage_identity(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from dsnnml.service.order_repository import ProductionOrderRepository
    from dsnnml.service.s3_temporal_pod_recovery import inspect_stage
    from dsnnml.service.s3_temporal_recovery import context_for
    from tests.service.test_temporal_field_api import recipe, wait

    data = source(tmp_path)
    jobs = tmp_path / "jobs"
    body = dict(name="synthetic HTTP identity", recipe_snapshot=recipe(),
        data_bindings={"pod.snapshots": data.to_dict()}, device="cpu", requested_delivery_format="onnx",
        initialization_policy="fresh")
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        run_id = response.json()["job_id"]
        info = wait(client, run_id)
        assert info["status"] == "succeeded", info
        record = ProductionOrderRepository(jobs).get_run_with_order(run_id)
        order = deepcopy(record["order"])
        # Local service evidence verifies fingerprints only, NOT remote S3 or
        # failed recovery. Never persist this private observation selector.
        order["s3_input_binding"] = {"contract": "internal-stage-observation-only"}
        before = snapshot(jobs / run_id)
        claim, _, result = inspect_stage(context_for(order, jobs, run_id), jobs / run_id / "stages", run_id)
        assert claim["projection"]["artifact_id"] == f"{run_id}:pod:coefficients"
        from dsnnml.service.checkpoint_integrity import inspect_checkpoint
        from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint

        network = context_for(order, jobs, run_id, component="LSTMBlackbox", upstream=result.output_artifacts["coefficients"])
        path, _, status = inspect_checkpoint(jobs / run_id / "checkpoints/in_progress", "LSTMBlackbox",
                                            network.node_id, network.execution_fingerprint)
        assert path is not None and status == "files_verified"
        # Original local runs lack the new service-owned strict binding. A
        # matching fingerprint does not allow retroactive identity backfill.
        with pytest.raises(ValueError, match="payload identity"):
            inspect_temporal_checkpoint(network)
        assert ProductionOrderRepository(jobs).get_run_with_order(run_id) == record
        assert snapshot(jobs / run_id) == before
