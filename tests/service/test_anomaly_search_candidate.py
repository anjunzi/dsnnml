"""One CPU epoch per candidate; selected delivery must never fit again."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dsnnml.domain.transformer_architecture import (
    STRUCTURAL_FIELDS,
    validate_transformer_definition,
)
from dsnnml.models.transformer_anomaly import TransformerAnomalyDetector
from dsnnml.service.anomaly_execution import (
    _parameters,
    build_anomaly_model_config,
    execute_transformer_anomaly,
)
from dsnnml.training.anomaly_data import (
    AnomalyDatasetError,
    open_anomaly_dataset,
    open_anomaly_search_dataset,
)
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.domain.test_transformer_architecture import draft
from tests.service.test_anomaly_execution import _arrays, _context


def arrays():
    values = _arrays()
    values["validation_windows"] = np.random.default_rng(87).normal(size=(3, 4, 2)).astype(np.float32)
    return values


@pytest.mark.parametrize("custom", [False, True])
def test_selection_only_uses_validation_and_selected_delivery_reuses_final_checkpoint(tmp_path, monkeypatch, custom):
    values = arrays()
    context = _context(tmp_path / "candidate", arrays=values, parameters={"batch_size": 12})
    if custom:
        parameters = context.payload["parameters"]
        for field in STRUCTURAL_FIELDS:
            parameters.pop(field, None)
        parameters["component_definition"] = validate_transformer_definition(draft(), require_digest=False)
    with monkeypatch.context() as guard:
        guard.setattr(np, "quantile", lambda *a, **k: pytest.fail("candidate calibrated threshold"))
        guard.setattr(torch.onnx, "export", lambda *a, **k: pytest.fail("candidate exported model"))
        result = execute_transformer_anomaly(context, _selection_only=True)
    assert set(result.metrics) == {"validation_standardized_mse"}
    assert result.artifacts == {} and result.output_artifacts == {}
    assert result.outputs["validation_samples"] == 3
    workspace = context.runtime.local_workspace()
    assert not (workspace / "card.json").exists() and not (workspace / "onnx").exists()
    store = RunCheckpointStore(workspace / "checkpoints" / "in_progress", component=context.component,
                               node_id=context.node_id, execution_fingerprint=context.execution_fingerprint)
    saved, status = store.load(store.root)
    assert status == "restored" and saved["completed_epoch"] == 1
    model = TransformerAnomalyDetector(build_anomaly_model_config(_parameters(context)))
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    with torch.no_grad():
        normalized = (torch.from_numpy(values["validation_windows"]) - saved["normalization_mean"]) / saved["normalization_scale"]
        expected = model.anomaly_score(normalized).numpy().mean(dtype=np.float64)
    assert result.metrics["validation_standardized_mse"] == float(expected)
    before = store.manifest_path.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("selected model retrained"))
    delivered = execute_transformer_anomaly(context, _require_completed=True)
    assert Path(delivered.artifacts["model"]).is_file()
    card = json.loads(Path(delivered.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["training"]["resumed_from_epoch"] == 1
    assert store.manifest_path.read_bytes() == before


def test_selected_delivery_refuses_missing_checkpoint_before_fit(tmp_path, monkeypatch):
    context = _context(tmp_path / "missing", arrays=arrays())
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("missing selection retrained"))
    with pytest.raises(ValueError, match="complete checkpoint"):
        execute_transformer_anomaly(context, _require_completed=True)


@pytest.mark.parametrize("fault", ["missing", "shape", "nan"])
def test_validation_is_mandatory_and_independent_of_ordinary_contract(tmp_path, fault):
    values = arrays()
    if fault == "missing":
        values.pop("validation_windows")
    elif fault == "shape":
        values["validation_windows"] = np.ones((2, 5, 2), dtype=np.float32)
    else:
        values["validation_windows"][0, 0, 0] = np.nan
    path = tmp_path / "data.npz"
    np.savez(path, **values)
    with open_anomaly_dataset(path) as ordinary:
        assert ordinary.validation_windows is None
    with pytest.raises(AnomalyDatasetError):
        with open_anomaly_search_dataset(path):
            pytest.fail("bad validation accepted")


def test_validation_map_is_closed_and_never_used_for_statistics(tmp_path):
    values = arrays()
    values["validation_windows"] += 10000
    path = tmp_path / "data.npz"
    np.savez(path, **values)
    scratch = tmp_path / "scratch"
    with open_anomaly_search_dataset(path, workspace=scratch) as data:
        mapping = data.validation_windows._mmap
        assert not data.validation_windows.flags.writeable
        mean, _ = data.training_statistics()
        np.testing.assert_allclose(mean, values["train_windows"].mean(axis=(0, 1)), atol=1e-6)
    assert mapping.closed and list(scratch.iterdir()) == []
