"""Preset networks with real owned CPU episode files; no public gate changes."""

import json

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.service.node_runner import (
    NodeExecutionContext,
    NodeExecutionEnvelope,
    NodeRuntimeResources,
)
from dsnnml.service.sac_training import train_sac
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.sac_offline import fit_sac, load_control_environment
from tests.service.test_sac_simulation import environment

PARAMETERS = {"episodes": 2, "horizon": 4, "batch_size": 2, "hidden": 4}


def context(root, *, order="owned-order", source="", device="cpu"):
    root.mkdir()
    envelope = NodeExecutionEnvelope(graph_id="preset-sac", component="SACAgent", node_id="agent",
        stage_id="stage-1", parameters=dict(PARAMETERS), execution_fingerprint="a" * 64)
    runtime = NodeRuntimeResources.from_local_workspace(root.name, root, device=device,
        metadata={"sac_training_id": order, "resume_source_run_id": source})
    return NodeExecutionContext(component="SACAgent", node_id="agent", stage_id="stage-1",
        execution_fingerprint=envelope.execution_fingerprint, envelope=envelope, runtime=runtime)


@pytest.fixture
def interrupted(tmp_path, monkeypatch):
    data = load_control_environment(environment(tmp_path / "environment.npz").local_path())
    source = context(tmp_path / "source")
    original = RunCheckpointStore.save

    def fail_after_save(store, payload, **kwargs):
        original(store, payload, **kwargs)
        raise RuntimeError("test interruption after complete episode")

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail_after_save)
        with pytest.raises(RuntimeError, match="test interruption"):
            train_sac(source, data, lambda point: None)
    return data, source


def test_preset_resume_matches_uninterrupted_and_keeps_source(interrupted, tmp_path, monkeypatch):
    data, source = interrupted
    root = source.runtime.local_workspace() / "checkpoints/in_progress"
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    target = context(tmp_path / "target", source="source")
    selected = []
    actual, report = train_sac(target, data, lambda point: None, on_selected_weights=selected.append)
    assert selected[0]["selected_episode"] == report["best_episode"]
    assert all(torch.equal(value, actual.state_dict()["actor." + key])
               for key, value in selected[0]["networks"]["actor"].items())
    expected, full = fit_sac(data, PARAMETERS)
    assert report["resumed_from_episode"] == 1 and report["resume_source_job_id"] == "source"
    assert report["history"] == full["history"] and report["test"] == full["test"]
    assert "component_definition" not in report
    for key, value in expected.state_dict().items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}
    events = [json.loads(line) for line in (tmp_path / "target/events.jsonl").read_text().splitlines()]
    assert [e["episode"] for e in events if e["event"] == "epoch"] == [2]
    # A completed local retry must not update again.
    from dsnnml.models.drl.sac import SACAgent

    monkeypatch.setattr(SACAgent, "update", lambda *a, **kw: pytest.fail("completed recovery updated"))
    restored = []
    _, complete = train_sac(target, data, lambda point: None, on_selected_weights=restored.append)
    assert complete["resumed_from_episode"] == 2
    assert restored[0]["content_sha256"] == selected[0]["content_sha256"]


@pytest.mark.parametrize("fault", ["foreign", "corrupt", "missing"])
def test_preset_bad_direct_source_never_restarts(interrupted, tmp_path, monkeypatch, fault):
    data, source = interrupted
    root = source.runtime.local_workspace() / "checkpoints/in_progress"
    if fault == "corrupt":
        next(root.glob("*.pt")).write_bytes(b"bad test-owned checkpoint")
    elif fault == "missing":
        for path in root.iterdir():
            path.unlink()
    before = {p.name: p.read_bytes() for p in root.iterdir()}
    target = context(tmp_path / "target", source="source", order="another-order" if fault == "foreign" else "owned-order")
    from dsnnml.models.drl.sac import SACAgent

    monkeypatch.setattr(SACAgent, "update", lambda *a, **kw: pytest.fail("invalid recovery trained"))
    with pytest.raises(ValueError):
        train_sac(target, data, lambda point: None)
    assert before == {p.name: p.read_bytes() for p in root.iterdir()}


@pytest.mark.parametrize("order", [None, "", "../foreign"])
def test_missing_owned_identity_fails_before_file_creation(tmp_path, order):
    ctx = context(tmp_path / "run", order=order)
    with pytest.raises(ValueError, match="owned training identity"):
        train_sac(ctx, {}, lambda point: None)
    assert list((tmp_path / "run").iterdir()) == []
