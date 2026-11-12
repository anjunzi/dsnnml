"""No-training checks of the published retention policy and cleanup guard."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.cnn_temporal_retention import (
    cnn_temporal_retention_policy,
    requires_cnn_temporal_retention,
)
from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.job_manager import JobManager
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def graph(*components):
    return {"nodes": [{"component": name, "node_id": "cnn" if name == "CNNFieldEncoder" else name,
                       "parameters": {}} for name in components]}


@pytest.mark.parametrize("extra", [(), ("UnknownFutureNode",)])
def test_composite_success_cleanup_retains_even_generic_namespace(tmp_path, extra):
    manager = JobManager(jobs_dir=tmp_path / "jobs")
    root = manager.jobs_dir / "run-owned"
    store = RunCheckpointStore(root / "checkpoints/in_progress", component="CNNFieldEncoder", node_id="cnn",
                               execution_fingerprint="a" * 64)
    store.save({"test_owned": True}, completed_epoch=1)
    before = {p.name: p.read_bytes() for p in store.root.iterdir()}
    try:
        manager._cleanup_succeeded_deferred_checkpoints("run-owned", recipe=graph("CNNFieldEncoder", "LSTMBlackbox", *extra))
        assert {p.name: p.read_bytes() for p in store.root.iterdir()} == before
        # Ordinary independent CNN retains its existing successful cleanup behavior.
        manager._cleanup_succeeded_deferred_checkpoints("run-owned", recipe=graph("CNNFieldEncoder"))
        assert not store.manifest_path.exists()
        assert not list(store.root.glob("*.pt"))
    finally:
        manager.shutdown()


def test_generic_retention_index_does_not_prune_temporal_recovery(tmp_path):
    root = tmp_path / "run-owned/cnn_temporal_training"
    store = RunCheckpointStore(root, component="LSTMBlackbox", node_id="cnn_temporal_lstm",
                               execution_fingerprint="b" * 64)
    store.save({"test_owned": True}, completed_epoch=1)
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    index = CheckpointIndex(tmp_path)
    index.rebuild()
    assert index.epoch_count() == 0
    index.prune_epochs(max_candidates_per_identity=1, max_age_days=1)
    assert {p.name: p.read_bytes() for p in root.iterdir()} == before


def test_public_capability_explains_retention_without_queuing_or_training(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        before = client.get("/jobs").json()
        response = client.get("/capabilities/cnn-temporal")
        assert response.status_code == 200
        policy = response.json()["retention_policy"]
        assert policy == cnn_temporal_retention_policy()
        assert policy["default_action"] == "retain"
        assert policy["cleanup_supported"] is policy["automatic_cleanup"] is False
        assert policy["integrity_verified"] is policy["references_checked"] is False
        assert all(item["description_zh"] and item["action"] == "retain" for item in policy["artifacts"])
        assert client.get("/jobs").json() == before
    expected = copy.deepcopy(policy)
    policy["artifacts"][0]["action"] = "delete"
    assert cnn_temporal_retention_policy() == expected


@pytest.mark.parametrize("recipe,expected", [
    (None, False), ({"nodes": None}, False), ({"nodes": [None, {"component": []}]}, False),
    (graph("CNNFieldEncoder"), False), (graph("LSTMBlackbox"), False),
    (graph("PODReducer", "LSTMBlackbox", "PODDecoder"), False),
    (graph("LSTMBlackbox", "CNNFieldEncoder"), True),
])
def test_policy_recognition_is_not_graph_admission(recipe, expected):
    assert requires_cnn_temporal_retention(recipe) is expected
