"""Internal search-level cross-Run continuation with no duplicate reservations."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dsnnml.service import anomaly_search_execution as execution
from dsnnml.service.anomaly_search_execution import execute_anomaly_search
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_search_execution import context


@pytest.mark.parametrize("epochs,steps,action", [(1, 1, "adopt_completed"), (2, 3, "resume")])
def test_search_continues_active_and_pending_candidates_and_publishes(tmp_path, monkeypatch, epochs, steps, action):
    source = context(tmp_path)
    source.payload["parameters"]["epochs"] = epochs
    save = RunCheckpointStore.save
    def stop(self, *args, **kwargs):
        save(self, *args, **kwargs)
        raise RuntimeError("source failed after epoch one")
    monkeypatch.setattr(RunCheckpointStore, "save", stop)
    with pytest.raises(RuntimeError, match="source failed"):
        execute_anomaly_search(source)
    monkeypatch.setattr(RunCheckpointStore, "save", save)
    source_root = source.runtime.local_workspace() / "anomaly-search"
    state = json.loads((source_root / "progress.json").read_text(encoding="utf-8"))
    before = {str(p.relative_to(source_root)): p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
    workspace = tmp_path / "resumed"
    workspace.mkdir()
    target = replace(source, runtime=NodeRuntimeResources.from_local_workspace("resumed-run", workspace, device="cpu"))
    request = dict(source_root=source_root, dataset_sha256=state["dataset_sha256"],
                   source_run_id=source.runtime.run_id, source_status="failed", charged_elapsed_seconds=state["elapsed_seconds"] + .1)
    calls = []
    adam = torch.optim.Adam.step
    def count(self, *args, **kwargs):
        calls.append(1)
        return adam(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", count)
    result = execute_anomaly_search(target, _recovery=request)
    report = result.outputs["summary"]["hpo"]
    assert len(calls) == steps
    assert report["reserved_epochs"] == 2 * epochs
    assert report["recovery"]["actions"] == [{"trial": 1, "action": action}, {"trial": 2, "action": "start"}]
    assert len(report["trials"]) == 2 and Path(result.artifacts["model"]).is_file()
    progress = json.loads((workspace / "anomaly-search/progress.json").read_text(encoding="utf-8"))
    assert progress["phase"] == "completed" and progress["elapsed_seconds"] > request["charged_elapsed_seconds"]
    assert progress["reserved_epochs"] == 2 * epochs
    assert before == {str(p.relative_to(source_root)): p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        execute_anomaly_search(target, _recovery=request)
    assert len(calls) == steps


def test_second_recovery_after_publish_failure_does_not_train_again(tmp_path, monkeypatch):
    source = context(tmp_path)
    publish = execution._publish
    def fail_publish(*args, **kwargs):
        raise OSError("publication failed")
    monkeypatch.setattr(execution, "_publish", fail_publish)
    with pytest.raises(OSError, match="publication failed"):
        execute_anomaly_search(source)
    def forbidden(*args, **kwargs):
        raise AssertionError("complete candidates must not train")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    previous = source
    charged = 0
    for number in (1, 2):
        root = previous.runtime.local_workspace() / "anomaly-search"
        state = json.loads((root / "progress.json").read_text(encoding="utf-8"))
        assert state["elapsed_seconds"] > charged
        charged = state["elapsed_seconds"] + .1
        workspace = tmp_path / f"retry-{number}"
        workspace.mkdir()
        target = replace(source, runtime=NodeRuntimeResources.from_local_workspace(f"retry-{number}", workspace, device="cpu"))
        request = dict(source_root=root, dataset_sha256=state["dataset_sha256"],
            source_run_id=previous.runtime.run_id, source_status="failed", charged_elapsed_seconds=charged)
        if number == 1:
            with pytest.raises(OSError, match="publication failed"):
                execute_anomaly_search(target, _recovery=request)
        else:
            monkeypatch.setattr(execution, "_publish", publish)
            result = execute_anomaly_search(target, _recovery=request)
            assert result.outputs["summary"]["hpo"]["reserved_epochs"] == 2
            assert all(item["action"] == "verify_completed" for item in result.outputs["summary"]["hpo"]["recovery"]["actions"])
        previous = target
