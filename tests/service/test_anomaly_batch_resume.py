"""Public-parameter Transformer recovery, at most two CPU epochs per fit."""

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.service import anomaly_execution
from tests.service.test_anomaly_resume import (
    _assert_same_training,
    _context,
    _data,
    _interrupted,
    _store,
)


@pytest.mark.parametrize("boundary", [1, 3, 4, 6])
@pytest.mark.parametrize("family", ["preset", "designed"])
def test_complete_batch_recovers_exact_training(tmp_path, boundary, family):
    data = _data(tmp_path / "windows.npz")
    options = {"epochs": 2, "checkpoint_interval_batches": 1}

    def context(name, source=""):
        result = _context(tmp_path / name, data, source=source, parameters=options)
        if family == "designed":
            from dsnnml.domain.transformer_architecture import (
                STRUCTURAL_FIELDS,
                validate_transformer_definition,
            )
            from tests.domain.test_transformer_architecture import draft

            parameters = result.payload["parameters"]
            for key in STRUCTURAL_FIELDS:
                parameters.pop(key, None)
            definition = draft()
            definition["architecture"]["dropout"] = .25
            parameters["component_definition"] = validate_transformer_definition(definition, require_digest=False)
        return result

    complete = anomaly_execution.execute_transformer_anomaly(context("complete"))
    source = context("interrupted")
    saved = _interrupted(source, point="anomaly_batch_complete", occurrence=boundary)
    assert saved["completed_epoch"] == (boundary - 1) // 3
    assert saved["completed_batches"] == (boundary - 1) % 3 + 1
    before = {p: p.read_bytes() for p in _store(source).root.iterdir()}
    target = context("resumed", source="interrupted")
    actual = anomaly_execution.execute_transformer_anomaly(target)
    assert actual.outputs["summary"]["resumed_from_batch"] == saved["completed_batches"]
    assert actual.outputs["summary"]["resume_source_job_id"] == "interrupted"
    _assert_same_training(complete, actual)
    assert before == {p: p.read_bytes() for p in _store(source).root.iterdir()}


def test_default_epoch_path_still_matches_with_two_epochs(tmp_path):
    data = _data(tmp_path / "windows.npz")
    options = {"epochs": 2}
    complete = anomaly_execution.execute_transformer_anomaly(_context(tmp_path / "complete", data, parameters=options))
    source = _context(tmp_path / "interrupted", data, parameters=options)
    saved = _interrupted(source)
    assert saved["completed_epoch"] == 1 and "batch_progress" not in saved
    target = _context(tmp_path / "resumed", data, source="interrupted", parameters=options)
    actual = anomaly_execution.execute_transformer_anomaly(target)
    assert actual.outputs["summary"]["resumed_from_epoch"] == 1
    _assert_same_training(complete, actual)


@pytest.mark.parametrize("boundary", [1, 2, 3, 4])
def test_interval_and_short_tail_recovery(tmp_path, boundary):
    data = _data(tmp_path / "windows.npz")
    options = {"epochs": 2, "batch_size": 5, "checkpoint_interval_batches": 2}
    expected = anomaly_execution.execute_transformer_anomaly(_context(tmp_path / "full", data, parameters=options))
    source = _context(tmp_path / "source", data, parameters=options)
    saved = _interrupted(source, point="anomaly_batch_complete", occurrence=boundary)
    assert saved["completed_epoch"] == (boundary - 1) // 2
    assert saved["completed_batches"] == (2 if boundary % 2 else 3)
    assert saved["batch_progress"]["cursor"] == (10 if boundary % 2 else 12)
    actual = anomaly_execution.execute_transformer_anomaly(
        _context(tmp_path / "target", data, source="source", parameters=options))
    _assert_same_training(expected, actual)


@pytest.mark.parametrize("fault", ["bytes", "missing", "fingerprint", "state", "local_over_source"])
def test_invalid_direct_progress_never_updates(tmp_path, monkeypatch, fault):
    data = _data(tmp_path / "windows.npz")
    options = {"epochs": 2, "checkpoint_interval_batches": 1}
    source = _context(tmp_path / "source", data, parameters=options)
    saved = _interrupted(source, point="anomaly_batch_complete", occurrence=1)
    target = _context(tmp_path / "target", data, source="source", parameters=options)
    if fault == "bytes":
        next(_store(source).root.glob("*.pt")).write_bytes(b"corrupt test checkpoint")
    elif fault == "missing":
        _store(source).manifest_path.unlink()
    elif fault in {"fingerprint", "state"}:
        if fault == "fingerprint":
            saved["training_fingerprint"] = "changed"
        else:
            saved["batch_progress"]["train_total"] = -1.
        _store(source).save(saved, completed_epoch=0, completed_batches=1)
    else:
        local = _store(target)
        local.root.mkdir(parents=True, exist_ok=True)
        local.manifest_path.write_bytes(b"{}")
    before = {p: p.read_bytes() for p in _store(source).root.iterdir()}
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid recovery trained"))
    with pytest.raises(ValueError):
        anomaly_execution.execute_transformer_anomaly(target)
    assert before == {p: p.read_bytes() for p in _store(source).root.iterdir()}
