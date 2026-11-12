"""End-to-end read-only preview using interrupted one-epoch CPU fits."""

import json

import pytest
import torch

from dsnnml.service import anomaly_search_execution as execution
from dsnnml.service import anomaly_search_preview as preview
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_search_execution import context


@pytest.mark.parametrize("epochs,completed,expected", [(1, False, "adopt_completed"),
    (2, False, "resume"), (1, True, "verify_completed")])
def test_preview_combines_real_evidence_and_rejects_progress_change(tmp_path, monkeypatch, epochs, completed, expected):
    source = context(tmp_path)
    source.payload["parameters"].update(epochs=epochs)
    if completed:
        source.payload["parameters"]["hpo"].update(max_trials=1, search_space={"d_model": [8]})
        def fail_publish(*args, **kwargs):
            raise RuntimeError("injected source failure")
        monkeypatch.setattr(execution, "_publish", fail_publish)
    else:
        original = RunCheckpointStore.save
        def fail_save(self, *args, **kwargs):
            original(self, *args, **kwargs)
            raise RuntimeError("injected source failure")
        monkeypatch.setattr(RunCheckpointStore, "save", fail_save)
    with pytest.raises(RuntimeError, match="injected"):
        execution.execute_anomaly_search(source)
    root = source.runtime.local_workspace() / "anomaly-search"
    path = root / "progress.json"
    state = json.loads(path.read_text(encoding="utf-8"))
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("preview cannot train")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    charge = state["elapsed_seconds"] + .1
    def observe():
        return preview.preview_recovery(source, root, state["dataset_sha256"], source_run_id=source.runtime.run_id,
            source_status="failed", charged_elapsed_seconds=charge)
    result = observe()
    assert result["observations"][0]["action"] == expected
    if not completed:
        assert result["observations"][1] == {"trial": 2, "action": "start"}
    assert result["charged_elapsed_seconds"] > charge
    assert result["charged_elapsed_seconds"] + result["remaining_seconds"] == pytest.approx(30)
    assert result["recovery_authorized"] is False
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    name = "inspect_completed_candidate" if completed else "inspect_active_candidate"
    original_inspect = getattr(preview, name)
    def change_after_inspection(*args, **kwargs):
        value = original_inspect(*args, **kwargs)
        path.write_bytes(path.read_bytes() + b" ")
        return value
    monkeypatch.setattr(preview, name, change_after_inspection)
    with pytest.raises(ValueError, match="source changed"):
        observe()
