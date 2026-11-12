"""Two real one-epoch CPU candidates; one selected, non-retrained delivery."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import anomaly_search_execution as search
from dsnnml.service.runner import build_production_node_runner
from tests.service.test_anomaly_execution import _context
from tests.service.test_anomaly_search_candidate import arrays


def context(tmp_path):
    value = _context(tmp_path / "search", arrays=arrays(), parameters={"batch_size": 12})
    value.payload["parameters"]["hpo"] = dict(search_space={"d_model": [8, 16]}, max_trials=2,
                                             timeout_seconds=30, seed=3)
    return value


def test_real_two_candidate_selection_and_one_delivery(tmp_path, monkeypatch):
    source = context(tmp_path)
    ref = source.inputs["training_data"]
    source = replace(source, inputs={"training_data": replace(ref,
        metadata={**ref.metadata, "contract_id": "window-anomaly-search-v1"})})
    before = source.inputs["training_data"].local_path().read_bytes()
    steps = []
    original = torch.optim.Adam.step
    def count_step(self, *args, **kwargs):
        steps.append(1)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", count_step)
    result = build_production_node_runner("TransformerAnomalyDetector").run(source)
    assert len(steps) == 2  # two candidates × one batch; final delivery has zero updates
    report = result.outputs["summary"]["hpo"]
    assert len(report["trials"]) == 2 and report["reserved_epochs"] == 2
    chosen = min(report["trials"], key=lambda row: (row["validation_standardized_mse"], row["trial"]))
    assert report["selected_trial"] == chosen["trial"]
    assert report["resume_supported"] is False
    assert Path(result.artifacts["model"]).is_file()
    root = source.runtime.local_workspace()
    assert Path(result.artifacts["base_card"]) == root / "anomaly/card.json"
    state = json.loads((root / "anomaly-search/progress.json").read_text(encoding="utf-8"))
    assert state["phase"] == "completed" and state["selected_trial"] == chosen["trial"]
    for row in report["trials"]:
        candidate_dir = root / "anomaly-search" / f"trial-{row['trial']:03d}"
        assert (candidate_dir / "onnx/blackbox_step.onnx").exists() is (row["trial"] == chosen["trial"])
        assert list((candidate_dir / "checkpoints/in_progress").glob("*.pt"))
    assert source.inputs["training_data"].local_path().read_bytes() == before
    with pytest.raises(ValueError, match="already exists"):
        search.execute_anomaly_search(source)
    assert len(steps) == 2


@pytest.mark.parametrize("failure", ["training", "cancel", "invalid_metric"])
def test_incomplete_candidates_never_publish_or_restart_budget(tmp_path, monkeypatch, failure):
    source = context(tmp_path)
    def fail(*args, **kwargs):
        if failure == "cancel":
            token = CancellationToken()
            token.request("test cancellation")
            token.raise_if_requested("candidate")
        if failure == "invalid_metric":
            return search.NodeExecutionResult(metrics={"validation_standardized_mse": float("nan")})
        raise RuntimeError("simulated candidate failure")
    monkeypatch.setattr(search, "execute_transformer_anomaly", fail)
    expected = {"training": RuntimeError, "cancel": CancellationRequested, "invalid_metric": ValueError}[failure]
    with pytest.raises(expected):
        search.execute_anomaly_search(source)
    root = source.runtime.local_workspace()
    state = json.loads((root / "anomaly-search/progress.json").read_text(encoding="utf-8"))
    assert state["reserved_epochs"] == 1 and state["trials"] == []
    assert state["phase"] == ("canceled" if failure == "cancel" else "failed")
    assert not (root / "card.json").exists() and not (root / "onnx").exists()
    with pytest.raises(ValueError, match="already exists"):
        search.execute_anomaly_search(source)
