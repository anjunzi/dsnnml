"""A committed POD followed by owner-side I/O failure has no LSTM progress."""

import hashlib
import json
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service import ordinary_process_authority as authority
from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.runner import DefaultJobRunner, JobContext
from dsnnml.service.s3_temporal_recovery import context_for
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_field_api import recipe
from tests.service.test_temporal_field_execution import source
from tests.service.test_temporal_pretraining_registration import proposed


def completed_source(tmp_path, monkeypatch, *, network_node_id="network"):
    graph = recipe()
    graph["nodes"][1]["node_id"] = network_node_id
    graph["edges"][0]["target_node"] = network_node_id
    graph["edges"][1]["source_node"] = network_node_id
    order = {"order_id": "pod-completed-order", "recipe_snapshot": graph,
        "data_bindings": {"pod.snapshots": source(tmp_path).to_dict()}, "initialization_policy": "fresh",
        "requested_delivery_format": "onnx", "s3_input_binding": {"contract": "internal-unstarted-test-only"}}
    run_id = "pod-completed-before-network"
    jobs, root = tmp_path / "jobs", tmp_path / "jobs" / run_id
    root.mkdir(parents=True)
    repository = ProductionOrderRepository(jobs)
    initial = {"job_id": run_id, "order_id": order["order_id"], "status": "pending",
        "source_job_id": "", "root_job_id": run_id, "attempt": 1,
        "device": "cpu", "execution_mode": "thread", "delivery_options": {}}
    repository.reserve(order=order, job_id=run_id, initial_run=initial,
        request_fingerprint="synthetic-completed-pod", idempotency_key=None)
    repository.upsert_run({**initial, "status": "running"})
    token = authority.begin(repository, run_id, order, "thread")
    pod = context_for(order, jobs, run_id)
    pointer = root / "stages" / (hashlib.sha256(f"{pod.stage_id}\0{pod.node_id}".encode()).hexdigest()[:20] + ".json")
    context = JobContext(job_id=run_id, device="cpu", job_dir=root,
        events_path=root / "events.jsonl", card_path=root / "card.json", model_path=root / "onnx/blackbox_step.onnx",
        extra={"production_order": order, "model_graph": order["recipe_snapshot"],
               "order_repository": repository, "ordinary_launch_token": token})
    original, failed = Path.resolve, []

    def resolved(path, *args, **kwargs):
        # Inject only an OS-path failure, after the real POD manifest was
        # committed. Do not replace the runner, authority or stage observer.
        if path == root and pointer.exists() and not failed:
            if json.loads(pointer.read_text("utf-8")).get("status") == "succeeded":
                failed.append(path)
                raise OSError("synthetic workspace resolution failed after POD commit")
        return original(path, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "resolve", resolved)
            with pytest.raises(OSError, match="synthetic workspace resolution failed after POD commit"):
                DefaultJobRunner()(context)
    finally:
        authority.returned(token)
        repository.upsert_run({**repository.get_run(run_id), "status": "failed"})
    assert failed == [root]
    assert json.loads(pointer.read_text("utf-8"))["status"] == "succeeded"
    assert len(list((root / "stages").glob("*.json"))) == 1
    nodes = [entry for entry in repository.get_run(run_id)[authority.FIELD]["processes"].values()
             if entry["role"] == "node"]
    assert len(nodes) == 1 and nodes[0]["node_id"] == "pod" and nodes[0]["state"] == "stopped"
    assert not list(root.rglob("*-resume.json"))
    return order, jobs, repository, run_id


@pytest.fixture(scope="module")
def ready_source(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        return completed_source(tmp_path_factory.mktemp("completed-pod-unstarted"), patch)


def test_completed_pod_then_unstarted_lstm_retains_stage_without_fake_checkpoint(ready_source):
    order, jobs, repository, run_id = ready_source
    root = jobs / run_id
    before = snapshot(root)
    guard = authority.prepare_recovery(repository, run_id, order)
    assert [record["run"]["job_id"] for record in guard["records"]] == [run_id]
    assert not guard["ordinary_recovery"].get("temporal_training")
    observation = guard["ordinary_recovery"]["temporal_pod_ready"]
    assert observation["phase"] == "pod_completed_before_training"
    assert observation["recovery_authorized"] is False
    assert "temporal_retry_fields" not in guard
    guard["recheck"]()
    assert snapshot(root) == before


def test_completed_pod_registration_binds_phase_without_starting_or_faking_training(ready_source):
    order, jobs, repository, run_id = ready_source
    guard = authority.prepare_recovery(repository, run_id, order)
    proposal = proposed(order)
    proposal.update(source_job_id=run_id, root_job_id=run_id,
        retry_request_fingerprint=hashlib.sha256(json.dumps({"source_job_id": run_id, "reason": "synthetic"},
            sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    before = snapshot(jobs / run_id)
    registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=proposal,
                                                    ordinary_recovery=guard["ordinary_recovery"])
    assert not replayed and registered["status"] == "pending"
    assert registered["s3_temporal_pretraining_claim"] == guard["ordinary_recovery"]["temporal_pod_ready"]
    assert "s3_temporal_checkpoint_claim" not in registered and "s3_temporal_pod_claim" not in registered
    assert authority.FIELD not in registered
    assert repository.get_run(proposal["job_id"]) == registered
    assert not (jobs / proposal["job_id"]).exists()
    assert snapshot(jobs / run_id) == before


@pytest.mark.parametrize("fault", ["manifest", "checkpoint", "training_progress", "network_output", "extra_stage"])
def test_ready_observation_rechecks_files_and_absence_before_acceptance(ready_source, fault):
    order, jobs, repository, run_id = ready_source
    root = jobs / run_id
    guard = authority.prepare_recovery(repository, run_id, order)
    pointer = next((root / "stages").glob("*.json"))
    stage = json.loads(pointer.read_text("utf-8"))
    path = {"manifest": pointer, "checkpoint": Path(stage["artifacts"]["checkpoint"]),
        "training_progress": root / "checkpoints/in_progress/unexplained-resume.json",
        "network_output": root / "temporal" / hashlib.sha256(b"network").hexdigest()[:24] / "unexplained.pt",
        "extra_stage": root / "stages/unexplained.json"}[fault]
    if fault == "network_output":
        network = next(node["node_id"] for node in order["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
        path = root / "temporal" / hashlib.sha256(network.encode()).hexdigest()[:24] / "unexplained.pt"
    original = path.read_bytes() if path.exists() else None
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.write_bytes((original or b"") + b" ")
        before = snapshot(root)
        with pytest.raises(RecoveryStopUnverifiedError):
            guard["recheck"]()
        assert snapshot(root) == before
    finally:
        if original is None:
            path.unlink()
        else:
            path.write_bytes(original)


def test_ready_pod_resigned_nonfinite_basis_is_not_accepted(ready_source):
    order, jobs, repository, run_id = ready_source
    root = jobs / run_id
    pointer = next((root / "stages").glob("*.json"))
    original_manifest = pointer.read_bytes()
    stage = json.loads(original_manifest)
    path = Path(stage["artifacts"]["checkpoint"])
    original_payload = path.read_bytes()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        payload["state_dict"]["field_mean"].fill_(float("nan"))
        torch.save(payload, path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        stage["artifact_integrity"]["checkpoint"].update(sha256=digest, size_bytes=path.stat().st_size)
        stage["output_artifacts"]["coefficients"]["checksum"] = "sha256:" + digest
        stage["outputs"]["stage_state"]["checksum"] = "sha256:" + digest
        pointer.write_text(json.dumps(stage), encoding="utf-8")
        before = snapshot(root)
        with pytest.raises(RecoveryStopUnverifiedError) as caught:
            authority.prepare_recovery(repository, run_id, order)
        # The byte descriptors agree: refusal must come from the isolated
        # numerical reader, not an earlier stale-checksum comparison.
        assert caught.value.__cause__.code == "TEMPORAL_READY_INSPECTION_INVALID"
        assert snapshot(root) == before
    finally:
        pointer.write_bytes(original_manifest)
        path.write_bytes(original_payload)


@pytest.mark.parametrize("fault", ["manifest", "checkpoint", "late_progress", "late_stage"])
def test_ready_observation_rejects_changes_during_geometry_read(ready_source, monkeypatch, fault):
    """A pinned initial stage is not enough when bytes change before return."""
    from dsnnml.domain.artifacts import ArtifactRef

    order, jobs, repository, run_id = ready_source
    root = jobs / run_id
    record = repository.get_run_with_order(run_id)
    pointer = next((root / "stages").glob("*.json"))
    stage = json.loads(pointer.read_text("utf-8"))
    geometry = ArtifactRef.from_value(order["data_bindings"]["pod.snapshots"]).local_path()
    path = {"manifest": pointer, "checkpoint": Path(stage["artifacts"]["checkpoint"]),
            "late_progress": root / "checkpoints/in_progress/late.pt",
            "late_stage": root / "stages/late.json"}[fault]
    saved = path.read_bytes() if path.exists() else None
    before = snapshot(root)
    original, reads, changed = Path.open, [], []

    def opened(candidate, *args, **kwargs):
        if candidate == pointer and args and args[0] == "rb":
            reads.append(candidate)
        if candidate == geometry and args and args[0] == "rb" and len(reads) >= 2 and not changed:
            # The initial POD stage and its byte recheck were already read.
            # Mutate only this test's files at the actual source-data I/O seam.
            changed.append(None)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((saved or b"") + b" ")
            changed[0] = snapshot(root)
        return original(candidate, *args, **kwargs)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", opened)
            with pytest.raises(RecoveryStopUnverifiedError):
                authority.prepare_recovery(repository, run_id, order)
        assert len(changed) == 1 and snapshot(root) == changed[0]
        assert repository.get_run_with_order(run_id) == record
        assert not list(root.rglob("*-resume.json"))
    finally:
        if saved is None:
            if path.exists():
                path.unlink()  # Only this case's deliberate synthetic fault.
        else:
            path.write_bytes(saved)
    assert snapshot(root) == before


@pytest.mark.parametrize("fault", ["request", "executor", "cache_origin", "source_bytes", "source_running"])
def test_completed_stage_cannot_replace_source_identity_or_stop_proof(ready_source, fault):
    from dsnnml.domain.artifacts import ArtifactRef

    order, jobs, repository, run_id = ready_source
    root = jobs / run_id
    pointer = next((root / "stages").glob("*.json"))
    original = pointer.read_bytes()
    stage = json.loads(original)
    source_path = ArtifactRef.from_value(order["data_bindings"]["pod.snapshots"]).local_path()
    source_bytes = source_path.read_bytes()
    run = repository.get_run(run_id)
    try:
        if fault == "request":
            stage["execution_request_id"] = "unrelated-invocation"
        elif fault == "executor":
            stage["execution_runtime"]["executor"] = "inline"
        elif fault == "cache_origin":
            stage["cache_origin"] = None
        elif fault == "source_bytes":
            source_path.write_bytes(source_bytes + b" ")
        else:
            repository.upsert_run({**run, "status": "running"})
        pointer.write_text(json.dumps(stage), encoding="utf-8")
        before = snapshot(root)
        with pytest.raises(RecoveryStopUnverifiedError):
            authority.prepare_recovery(repository, run_id, order)
        assert snapshot(root) == before
    finally:
        pointer.write_bytes(original)
        source_path.write_bytes(source_bytes)
        repository.upsert_run(run)
