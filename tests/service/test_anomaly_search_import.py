"""Real cross-Run transfer: zero-step reuse or just the remaining epoch."""

import json
from dataclasses import replace

import pytest
import torch

from dsnnml.service import anomaly_search_execution as execution
from dsnnml.service import anomaly_search_import as importer
from dsnnml.service.anomaly_execution import execute_transformer_anomaly
from dsnnml.service.anomaly_search_evidence import trial_fingerprint
from dsnnml.service.anomaly_search_import import import_recovery
from dsnnml.service.anomaly_search_plan import _context
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_search_execution import context


@pytest.mark.parametrize("epochs,steps", [(1, 0), (2, 1)])
def test_transfer_and_resume_only_remaining_epochs(tmp_path, monkeypatch, epochs, steps):
    source = context(tmp_path)
    source.payload["parameters"].update(epochs=epochs)
    source.payload["parameters"]["hpo"].update(max_trials=1, search_space={"d_model": [8]})
    save = RunCheckpointStore.save
    def fail_after_save(self, *args, **kwargs):
        save(self, *args, **kwargs)
        raise RuntimeError("source interrupted after epoch one")
    monkeypatch.setattr(RunCheckpointStore, "save", fail_after_save)
    with pytest.raises(RuntimeError, match="interrupted"):
        execution.execute_anomaly_search(source)
    monkeypatch.setattr(RunCheckpointStore, "save", save)
    root = source.runtime.local_workspace() / "anomaly-search"
    state = json.loads((root / "progress.json").read_text(encoding="utf-8"))
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    destination = tmp_path / "destination"
    destination.mkdir()
    new = replace(source, runtime=NodeRuntimeResources.from_local_workspace("new-run", destination, device="cpu"))
    target = destination / "anomaly-search"
    copy_verified = importer._copy_verified
    def fail_transfer(*args, **kwargs):
        copy_verified(*args, **kwargs)
        raise OSError("injected copy failure")
    monkeypatch.setattr(importer, "_copy_verified", fail_transfer)
    with pytest.raises(OSError, match="copy failure"):
        import_recovery(new, root, target, state["dataset_sha256"], source_run_id=source.runtime.run_id,
            source_status="failed", charged_elapsed_seconds=state["elapsed_seconds"] + .1)
    assert not target.exists() and not list(destination.glob("anomaly-import-*"))
    monkeypatch.setattr(importer, "_copy_verified", copy_verified)
    receipt = import_recovery(new, root, target, state["dataset_sha256"], source_run_id=source.runtime.run_id,
        source_status="failed", charged_elapsed_seconds=state["elapsed_seconds"] + .1)
    assert receipt["status"] == "imported_not_executed"
    assert receipt["charged_elapsed_seconds"] + receipt["remaining_seconds"] == pytest.approx(30)
    assert json.loads((target / "recovery.json").read_text(encoding="utf-8")) == receipt
    with pytest.raises(ValueError, match="distinct new Run"):
        import_recovery(new, root, target, state["dataset_sha256"], source_run_id=source.runtime.run_id,
            source_status="failed", charged_elapsed_seconds=state["elapsed_seconds"] + .1)
    parameters = receipt["search_identity"]["value"]["candidates"][0]
    pinned = replace(source.inputs["training_data"], uri=(target / "dataset.npz").as_uri(),
                     checksum="sha256:" + state["dataset_sha256"])
    trial = replace(_context(new, parameters), inputs={"training_data": pinned},
        execution_fingerprint=trial_fingerprint(source.execution_fingerprint, state["dataset_sha256"], 1, parameters),
        runtime=NodeRuntimeResources.from_local_workspace("new-run", target / "trial-001", device="cpu"))
    calls = []
    adam_step = torch.optim.Adam.step
    def counted(self, *args, **kwargs):
        calls.append(1)
        return adam_step(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", counted)
    result = execute_transformer_anomaly(trial, _selection_only=True)
    assert len(calls) == steps
    assert result.outputs["completed_epoch"] == epochs
    assert result.metrics["validation_standardized_mse"] >= 0
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert not list(destination.glob("anomaly-import-*"))
