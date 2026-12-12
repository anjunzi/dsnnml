"""Explicit-source rejection at executor seams; no optimizer updates.

Temporal coverage starts at _network with a synthetic prepared parent, not API
admission. Fresh-order controls must still reach their training boundary.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeRuntimeResources,
)
from dsnnml.training.resume_checkpoint import RunCheckpointStore


class TrainingReached(RuntimeError):
    pass


class BeforeTraining(CancellationToken):
    def raise_if_requested(self, safe_point=""):
        if safe_point in ("anomaly_epoch", "anomaly_batch"):
            raise TrainingReached("strict-retry: invalid explicit source reached fresh training boundary")
        super().raise_if_requested(safe_point)


@pytest.fixture(autouse=True)
def forbid_optimizer_update(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("strict-retry diagnostic must not update an optimizer")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)


@pytest.fixture
def observed_loads(monkeypatch, record_property):
    original, observations = RunCheckpointStore.load, []
    def load(store, root):
        payload, status = original(store, root)
        observations.append({"source": "/".join(Path(root).parts[-3:]) if root else None,
                             "status": status, "payload_present": payload is not None})
        return payload, status
    monkeypatch.setattr(RunCheckpointStore, "load", load)
    yield observations
    record_property("source_load_observations", json.dumps(observations))


def source_store(workspace, component, node, fingerprint, problem):
    store = RunCheckpointStore(workspace / "checkpoints/in_progress", component=component,
                               node_id=node, execution_fingerprint=fingerprint)
    if problem == "malformed_manifest":
        store.manifest_path.write_text("{", encoding="utf-8")
    elif problem == "invalid_payload":
        store.save({"training_fingerprint": "wrong-identity"}, completed_epoch=1)
    return store


@pytest.mark.parametrize("problem,mode", [
    ("missing", "local"), ("malformed_manifest", "local"), ("invalid_payload", "local"),
    ("missing", "strict"), ("missing", "fresh"),
])
def test_anomaly_explicit_source_rejected_before_training(tmp_path, observed_loads, record_property, problem, mode):
    from dsnnml.service.anomaly_execution import execute_transformer_anomaly
    from tests.service.test_anomaly_resume import _context, _data

    data = _data(tmp_path / "windows.npz")
    context = _context(tmp_path / "new-run", data, source="old-run" if mode != "fresh" else "")
    store = source_store(tmp_path / "old-run", context.component, context.node_id,
                         context.execution_fingerprint, problem)
    before = {p.relative_to(store.root): p.read_bytes() for p in store.root.iterdir() if p.is_file()}
    if mode == "strict":
        context.runtime.metadata["s3_strict_resume"] = True
    context.cancellation_token = BeforeTraining()
    try:
        expected = TrainingReached if mode == "fresh" else ValueError
        with pytest.raises(expected, match="strict-retry|resume|checkpoint"):
            execute_transformer_anomaly(context)
    finally:
        assert context.runtime.metadata.get("resume_source_run_id", "") == ("old-run" if mode != "fresh" else "")
        if mode != "fresh":
            assert any(row["source"] == "old-run/checkpoints/in_progress" for row in observed_loads)
        events = tmp_path / "new-run/events.jsonl"
        if events.exists():
            record_property("events_before_training_guard", events.read_text(encoding="utf-8"))
        assert before == {p.relative_to(store.root): p.read_bytes() for p in store.root.iterdir() if p.is_file()}
        assert not (tmp_path / "new-run/card.json").exists()


@pytest.mark.parametrize("problem,mode", [
    ("missing", "epoch"), ("missing_directory", "epoch"),
    ("malformed_manifest", "epoch"), ("missing", "batch"), ("missing", "fresh"),
])
def test_temporal_network_explicit_source_rejected_before_fit(tmp_path, monkeypatch, observed_loads, problem, mode):
    import dsnnml.service.temporal_candidate_stages as stages
    from dsnnml.training.temporal_field_data import load_temporal_field
    from dsnnml.training.temporal_field_training import temporal_source_identity
    from tests.service.test_temporal_field_execution import source

    data_ref = source(tmp_path)
    data = load_temporal_field(data_ref.local_path(), field_variables=["pressure"],
                               point_ids=["a", "b", "c"], sequence_length=3)
    model = torch.nn.Module()
    model.add_module("pod", torch.nn.Linear(1, 1, bias=False))
    parent = SimpleNamespace(model=model, basis_identity="a" * 64, pod_report={}, field_variables=["pressure"])
    prepared = SimpleNamespace(parent=parent, data=data, lineage={}, parent_evidence={},
                               budget={"epochs": 1, "lr": .001, "checkpoint_interval_batches": int(mode == "batch")})
    workspace = tmp_path / "new-run"
    workspace.mkdir()
    projection = workspace / "projection.pt"
    torch.save({"schema": "temporal-candidate-projection-v1", "candidate_id": "candidate",
                "lineage": {}, "source_identity": temporal_source_identity(data),
                "basis_identity": parent.basis_identity, "state_dict": model.pod.state_dict(), "fit_report": {}}, projection)
    ref = ArtifactRef.from_local_file("projection", projection, kind="stage_output", format="pytorch",
                                     metadata={"candidate_id": "candidate"})
    envelope = NodeExecutionEnvelope(graph_id="graph", component="LSTMBlackbox", node_id="lstm",
        stage_id="network", input_ports=("coefficients",), output_ports=("predicted_coefficients",),
        inputs={"coefficients": ref}, parameters={}, execution_fingerprint="b" * 64)
    runtime = NodeRuntimeResources.from_local_workspace("new-run", workspace, device="cpu",
        metadata={"resume_source_run_id": "old-run" if mode != "fresh" else ""})
    context = NodeExecutionContext(component="LSTMBlackbox", node_id="lstm", stage_id="network",
        inputs={"coefficients": ref}, payload={}, envelope=envelope, runtime=runtime,
        execution_fingerprint="b" * 64)
    old = tmp_path / "old-run"
    old.mkdir()
    if problem != "missing_directory":
        source_store(old, "LSTMBlackbox", "lstm", "b" * 64, problem)
    before = {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
    def guard(*args, **kwargs):
        assert kwargs["resume"] is None
        raise TrainingReached("strict-retry: invalid explicit source reached fresh training boundary")
    monkeypatch.setattr(stages, "fit_temporal_candidate", guard)
    try:
        expected = TrainingReached if mode == "fresh" else ValueError
        with pytest.raises(expected, match="strict-retry|source epoch"):
            stages._network(context, {"candidate_id": "candidate"}, prepared, workspace)
    finally:
        assert runtime.metadata["resume_source_run_id"] == ("old-run" if mode != "fresh" else "")
        if mode != "fresh":
            assert any(row["source"] == "old-run/checkpoints/in_progress" for row in observed_loads)
        assert before == {p.relative_to(old): p.read_bytes() for p in old.rglob("*") if p.is_file()}
        assert not (workspace / "model.pt").exists()
