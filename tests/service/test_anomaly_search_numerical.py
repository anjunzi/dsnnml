"""One tiny trained source; numerical inspection never updates its weights."""

import copy
import json
from dataclasses import replace

import pytest
import torch

from dsnnml.service import anomaly_search_execution as execution
from dsnnml.service.anomaly_search_evidence import trial_fingerprint
from dsnnml.service.anomaly_search_numerical import (
    inspect_active_candidate,
    inspect_completed_candidate,
)
from dsnnml.service.anomaly_search_plan import plan_anomaly_search
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_search_execution import context


def test_recompute_completed_validation_without_steps_or_source_writes(tmp_path, monkeypatch):
    source = context(tmp_path)
    source.payload["parameters"]["hpo"].update(max_trials=1, search_space={"d_model": [8]})
    def stop_publish(*args, **kwargs):
        raise OSError("test publication interruption")
    monkeypatch.setattr(execution, "_publish", stop_publish)
    with pytest.raises(OSError):
        execution.execute_anomaly_search(source)
    root = source.runtime.local_workspace() / "anomaly-search"
    state = json.loads((root / "progress.json").read_text(encoding="utf-8"))
    record = state["trials"][0]
    parameters = record["parameters"]
    trial = replace(source, execution_fingerprint=trial_fingerprint(source.execution_fingerprint,
        state["dataset_sha256"], 1, parameters))
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("numerical inspection must never train")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    rng = torch.get_rng_state().clone()
    result = inspect_completed_candidate(trial, root, 1, parameters, record, state["dataset_sha256"], check=lambda: None)
    assert result["numerical_status"] == "verified" and result["recovery_authorized"] is False
    assert result["validation_standardized_mse"] == pytest.approx(record["validation_standardized_mse"])
    assert torch.equal(rng, torch.get_rng_state())
    forged = copy.deepcopy(record)
    forged["validation_standardized_mse"] += 1
    with pytest.raises(ValueError, match="validation evidence differs"):
        inspect_completed_candidate(trial, root, 1, parameters, forged, state["dataset_sha256"], check=lambda: None)
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    # Re-sign deliberately invalid numerical state: byte integrity alone must
    # not let corrupted weights, optimizer, normalization or RNG pass.
    pointer = record["checkpoint"]
    checkpoint = (root / pointer["path"]).parent / pointer["manifest"]["checkpoint_file"]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    store = RunCheckpointStore(checkpoint.parent, component=source.component, node_id=source.node_id,
                               execution_fingerprint=trial.execution_fingerprint)
    for defect in ("model", "adam", "normalization", "rng"):
        corrupt = copy.deepcopy(payload)
        if defect == "model":
            next(iter(corrupt["model_state_dict"].values())).fill_(float("nan"))
        elif defect == "adam":
            next(iter(corrupt["optimizer_state_dict"]["state"].values()))["step"].fill_(99)
        elif defect == "normalization":
            corrupt["normalization_mean"].add_(1)
        else:
            corrupt["torch_rng_state"] = torch.zeros(1, dtype=torch.uint8)
        store.save(corrupt, completed_epoch=1)
        evidence = copy.deepcopy(record)
        evidence["checkpoint"] = checkpoint_snapshot(root, 1, source.component, source.node_id, 1)
        with pytest.raises((ValueError, RuntimeError)):
            inspect_completed_candidate(trial, root, 1, parameters, evidence, state["dataset_sha256"], check=lambda: None)
        assert torch.equal(rng, torch.get_rng_state())


def test_missing_active_checkpoint_never_implies_fresh_restart(tmp_path):
    source = context(tmp_path)
    parameters = plan_anomaly_search(source)[0]
    with pytest.raises(ValueError, match="missing or unreadable"):
        inspect_active_candidate(source, tmp_path / "absent", 1, parameters, "0" * 64, check=lambda: None)


@pytest.mark.parametrize("epochs,action", [(1, "adopt_completed"), (2, "resume")])
def test_actual_active_checkpoint_is_classified_without_retraining(tmp_path, monkeypatch, epochs, action):
    source = context(tmp_path)
    source.payload["parameters"].update(epochs=epochs)
    source.payload["parameters"]["hpo"].update(max_trials=1, search_space={"d_model": [8]})
    original = RunCheckpointStore.save
    def interrupted_save(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise RuntimeError("simulated failure after first durable epoch")
    monkeypatch.setattr(RunCheckpointStore, "save", interrupted_save)
    with pytest.raises(RuntimeError, match="durable epoch"):
        execution.execute_anomaly_search(source)
    root = source.runtime.local_workspace() / "anomaly-search"
    state = json.loads((root / "progress.json").read_text(encoding="utf-8"))
    assert state["trials"] == [] and state["active_trial"] == 1
    parameters = state["search_identity"]["value"]["candidates"][0]
    trial = replace(source, execution_fingerprint=trial_fingerprint(source.execution_fingerprint,
        state["dataset_sha256"], 1, parameters))
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    def forbidden(*args, **kwargs):
        raise AssertionError("inspection cannot train")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    result = inspect_active_candidate(trial, root, 1, parameters, state["dataset_sha256"], check=lambda: None)
    assert result["action"] == action and result["completed_epoch"] == 1
    assert result["recovery_authorized"] is False
    if epochs == 1:
        assert result["recovered_record"]["validation_samples"] == 3
        assert result["validation_standardized_mse"] >= 0
    else:
        assert result["recovered_record"] is None and result["validation_standardized_mse"] is None
    assert before == {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
