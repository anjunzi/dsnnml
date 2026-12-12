"""Recorded failed upstream processes can prove absence, not grant training."""

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import build_production_node_runner_registry
from dsnnml.service.s3_temporal_recovery import context_for
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_execution import source


def failed_upstream(tmp_path, *, returned=True, unresolved=False, recorded_device="cpu", source_job_id=""):
    sample = Path(__file__).resolve().parents[2] / "sample_data/minimal_same_grid_temporal/production_order.local.json"
    order = json.loads(sample.read_text("utf-8"))
    order.update(order_id="synthetic-pretraining-order", initialization_policy="fresh",
                 s3_input_binding={"contract": "internal-stage-observation-only"})
    order["data_bindings"]["pod.snapshots"] = source(tmp_path).to_dict()
    jobs, run_id = tmp_path / "jobs", "source"
    root = jobs / run_id
    root.mkdir(parents=True)
    context = context_for(order, jobs, run_id)
    # Real filesystem collision in this new fixture: the original POD writer
    # cannot replace a directory with its completed projection file.
    blocked = root / "temporal" / hashlib.sha256(context.node_id.encode()).hexdigest()[:24] / "projection.pt"
    blocked.mkdir(parents=True)
    repository = ProductionOrderRepository(jobs)
    initial = dict(job_id=run_id, order_id=order["order_id"], status="pending", source_job_id=source_job_id,
                   root_job_id=run_id, attempt=1, device=recorded_device, execution_mode="thread", delivery_options={})
    repository.reserve(order=order, job_id=run_id, initial_run=initial,
                       request_fingerprint="synthetic-upstream-failure", idempotency_key=None)
    repository.upsert_run({**initial, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    request = NodeExecutionRequest(request_id=f"{run_id}:{context.stage_id}:{context.node_id}",
        envelope=context.envelope, runtime=replace(context.runtime, metadata={
            **context.runtime.metadata, "ordinary_launch_token": token, "executor": "node_process"}))
    with pytest.raises(NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=30).execute(build_production_node_runner_registry("PODReducer"),
            request, observer=StageManifestStore(root / "stages"))
    if unresolved:
        future = request.to_dict()
        future["request_id"] = "source:stage-2:network"
        future["envelope"].update(component="LSTMBlackbox", node_id="network", stage_id="stage-2")
        authority.prepare(token, "node", json.dumps(future))
    if returned:
        authority.returned(token)
    repository.upsert_run({**repository.get_run(run_id), "status": "failed"})
    stage = next((root / "stages").glob("*.json"))
    assert json.loads(stage.read_text("utf-8"))["status"] == "failed"
    assert not (root / "checkpoints/in_progress").exists()
    return order, jobs, repository


def test_recorded_pod_failure_observes_unstarted_training_without_source_writes(tmp_path):
    order, jobs, repository = failed_upstream(tmp_path)
    before = snapshot(jobs / "source")
    guard = authority.prepare_recovery(repository, "source", order)
    observation = guard["ordinary_recovery"]["temporal_pretraining"]
    assert observation["contract"] == "temporal-pretraining-observation-v1"
    assert observation["recovery_authorized"] is False
    assert observation["source_job_id"] == "source"
    assert observation["phase"] == "upstream_failed_before_training"
    assert observation["upstream_node_id"] == "pod" and observation["node_id"] == "network"
    guard["recheck"]()
    assert snapshot(jobs / "source") == before


@pytest.mark.parametrize("recorded_device,source_job_id", [("cuda:0", ""), ("cpu", False), ("cpu", 0)])
def test_failed_phase_refuses_conflicting_run_identity(tmp_path, recorded_device, source_job_id):
    # Only the new Run metadata is varied; the actual POD invocation stays on CPU.
    order, jobs, repository = failed_upstream(tmp_path, recorded_device=recorded_device,
                                             source_job_id=source_job_id)
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.prepare_recovery(repository, "source", order)
    assert snapshot(jobs / "source") == before


@pytest.fixture(scope="module")
def stopped_upstream(tmp_path_factory):
    return failed_upstream(tmp_path_factory.mktemp("stopped-upstream"))


@pytest.mark.parametrize("fault", ["fingerprint", "graph", "runtime", "executor", "request", "cache_bool",
    "output", "extra_stage", "progress", "network_artifact", "source_bytes"])
def test_failed_upstream_observation_refuses_changed_or_ambiguous_sources(stopped_upstream, fault):
    order, jobs, repository = stopped_upstream
    root = jobs / "source"
    pointer = next((root / "stages").glob("*.json"))
    saved = pointer.read_bytes()
    stage = json.loads(saved)
    created, changed_source = None, None
    try:
        if fault in {"extra_stage", "progress", "network_artifact"}:
            created = (root / "stages/extra.json" if fault == "extra_stage" else
                       root / "checkpoints/in_progress/partial.tmp" if fault == "progress" else
                       root / "temporal" / hashlib.sha256(b"network").hexdigest()[:24] / "partial.pt")
            created.parent.mkdir(parents=True, exist_ok=True)
            created.write_bytes(b"new synthetic unexplained evidence")
        elif fault == "source_bytes":
            from dsnnml.domain.artifacts import ArtifactRef

            path = ArtifactRef.from_value(order["data_bindings"]["pod.snapshots"]).local_path()
            changed_source = path, path.read_bytes()
            path.write_bytes(changed_source[1] + b"synthetic changed source")
        else:
            if fault == "fingerprint":
                stage["execution_fingerprint"] = "0" * 64
            elif fault == "graph":
                stage["execution_envelope"]["graph_id"] = "unrelated-graph"
            elif fault == "runtime":
                stage["execution_runtime"]["run_id"] = "unrelated-run"
            elif fault == "executor":
                stage["execution_runtime"]["executor"] = "inline"
            elif fault == "request":
                stage["execution_request_id"] = "unrelated-request"
            elif fault == "cache_bool":
                stage["cache_reusable"] = 0
            else:
                stage["outputs"] = {"unproved_training": True}
            pointer.write_text(json.dumps(stage), encoding="utf-8")
        before = snapshot(root)
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(repository, "source", order)
        assert snapshot(root) == before
    finally:
        pointer.write_bytes(saved)
        if created is not None:
            created.unlink()  # Only the fault file made by this test.
        if changed_source is not None:
            changed_source[0].write_bytes(changed_source[1])


@pytest.mark.parametrize("fault", ["owner_active", "unresolved_launch"])
def test_upstream_failure_does_not_weaken_original_stop_requirements(tmp_path, fault):
    order, jobs, repository = failed_upstream(tmp_path, returned=fault != "owner_active",
                                             unresolved=fault == "unresolved_launch")
    before = snapshot(jobs / "source")
    with pytest.raises(RecoveryStopUnverifiedError):
        authority.prepare_recovery(repository, "source", order)
    assert snapshot(jobs / "source") == before


def test_readonly_pretraining_observation_cannot_supply_a_pod_claim(stopped_upstream):
    from tests.service.test_s3_temporal_lineage import pending

    order, jobs, repository = stopped_upstream
    guard = authority.prepare_recovery(repository, "source", order)
    before = snapshot(jobs / "source")
    with pytest.raises(ValueError, match="pretraining observation cannot carry POD/checkpoint"):
        repository.reserve_retry(source=guard["records"][0], initial_run=pending(order, None),
                                 ordinary_recovery=guard["ordinary_recovery"])
    assert repository.get_run("pending-child") is None and snapshot(jobs / "source") == before


def test_real_started_lstm_cannot_be_disguised_as_failed_upstream(tmp_path):
    from tests.service.test_s3_temporal_lineage import completed

    order, jobs, _ = completed(tmp_path, supervised=True)
    root = jobs / "source"
    pointer = next(path for path in (root / "stages").glob("*.json")
                   if json.loads(path.read_text("utf-8"))["component"] == "PODReducer")
    stage = json.loads(pointer.read_text("utf-8"))
    stage["status"] = "failed"
    pointer.write_text(json.dumps(stage), encoding="utf-8")
    before = snapshot(root)
    with pytest.raises(RecoveryStopUnverifiedError) as error:
        authority.prepare_recovery(ProductionOrderRepository(jobs), "source", order)
    assert "recorded node invocations" in str(error.value.__cause__)
    assert snapshot(root) == before


def test_pretraining_recheck_refuses_stage_change_without_source_writes(stopped_upstream):
    order, jobs, repository = stopped_upstream
    guard = authority.prepare_recovery(repository, "source", order)
    pointer = next((jobs / "source/stages").glob("*.json"))
    saved = pointer.read_bytes()
    try:
        pointer.write_bytes(saved + b" ")
        before = snapshot(jobs / "source")
        with pytest.raises(RecoveryStopUnverifiedError):
            guard["recheck"]()
        assert snapshot(jobs / "source") == before
    finally:
        pointer.write_bytes(saved)


def test_progress_appearing_during_final_input_read_is_refused(stopped_upstream, monkeypatch):
    from dsnnml._paths import plain_path
    from dsnnml.domain.artifacts import ArtifactRef

    order, jobs, repository = stopped_upstream
    guard = authority.prepare_recovery(repository, "source", order)
    data = ArtifactRef.from_value(order["data_bindings"]["pod.snapshots"]).local_path()
    root = jobs / "source"
    residue = root / "checkpoints/in_progress/late.tmp"
    original, changed = Path.open, []

    def opened(path, *args, **kwargs):
        if plain_path(path) == data and args and args[0] == "rb" and not changed:
            residue.parent.mkdir(parents=True, exist_ok=True)
            residue.write_bytes(b"synthetic late progress")
            changed.append(snapshot(root))
        return original(path, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", opened)
            with pytest.raises(RecoveryStopUnverifiedError):
                guard["recheck"]()
        assert len(changed) == 1 and snapshot(root) == changed[0]
    finally:
        if residue.exists():
            residue.unlink()  # Only this new synthetic late-file injection.
