"""Real local progress never substitutes a declared failed-retry source."""
import os
from pathlib import Path

import pytest

from tests.service.test_epoch_retry_invalid_source_api import files
from tests.service.test_temporal_snapshot import valid_payload  # noqa: F401


def test_anomaly_local_progress_cannot_replace_declared_source(tmp_path):
    from dsnnml.service.anomaly_execution import execute_transformer_anomaly
    from tests.service.test_anomaly_resume import _context, _data, _interrupted

    data = _data(tmp_path / "data.npz")
    root = tmp_path / "local"
    _interrupted(_context(root, data))
    (tmp_path / "missing-source").mkdir()
    before = files(root)
    with pytest.raises(ValueError, match="anomaly explicit resume rejected: source_missing"):
        execute_transformer_anomaly(_context(root, data, source="missing-source"))
    assert files(root) == before
    # Same valid local state remains usable without an explicit other source.
    result = execute_transformer_anomaly(_context(root, data))
    assert result.outputs["summary"]["resumed_from_epoch"] == 1
    assert result.outputs["summary"]["resume_source_job_id"] == "local"


def test_temporal_local_progress_cannot_replace_declared_source(tmp_path, valid_payload, monkeypatch):  # noqa: F811
    from tests.service.test_temporal_candidate_stages import chain, setup

    recipe, ref = setup(tmp_path, valid_payload)
    root = tmp_path / "local"
    replace = os.replace

    def fail_native_publish(source, destination, *args, **kwargs):
        if Path(destination).name == "model.pt":
            raise OSError("injected local candidate native storage failure")
        return replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(os, "replace", fail_native_publish)
        with pytest.raises(Exception, match="injected local candidate native storage failure"):
            chain(root, recipe, ref)
    progress = files(root / "checkpoints/in_progress")
    assert progress
    (tmp_path / "missing-source").mkdir()
    with pytest.raises(Exception, match="temporal candidate source epoch failed integrity: source_missing"):
        chain(root, recipe, ref, source_id="missing-source")
    assert files(root / "checkpoints/in_progress") == progress
    result = chain(root, recipe, ref)
    assert result[-1].outputs["summary"]["resumed_from_epoch"] == 2
    assert result[-1].outputs["summary"]["resume_source_job_id"] == "local"
