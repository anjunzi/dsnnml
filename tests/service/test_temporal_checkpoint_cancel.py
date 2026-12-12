"""Cancellation is not corrupted checkpoint data; no source writes."""

from dataclasses import replace
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_checkpoint_validation import completed


@pytest.mark.parametrize("phase", ["early", "final"])
def test_cancel_during_source_read_remains_cancellation(tmp_path, monkeypatch, phase):
    from dsnnml.service.temporal_checkpoint_validation import inspect_temporal_checkpoint
    from dsnnml.training import temporal_candidate_resume

    context = completed(tmp_path)
    token = CancellationToken()
    context = replace(context, cancellation_token=token)
    projection = context.inputs["coefficients"].local_path()
    original_open = Path.open
    original_validate = temporal_candidate_resume.validate_resume
    requested = []
    validated = []

    def validate(*args, **kwargs):
        result = original_validate(*args, **kwargs)
        validated.append(True)
        return result

    def opened(path, *args, **kwargs):
        # The projection is also read before semantic validation. Only the
        # later read proves cancellation during the final independent recheck.
        if path == projection and not requested and (phase == "early" or validated):
            requested.append(bool(validated))
            token.request("synthetic user cancellation during " + phase + " source read")
        return original_open(path, *args, **kwargs)

    before, rng = snapshot(tmp_path), torch.get_rng_state().clone()
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", opened)
        patch.setattr(temporal_candidate_resume, "validate_resume", validate)
        with pytest.raises(CancellationRequested):
            inspect_temporal_checkpoint(context)
    assert requested and snapshot(tmp_path) == before
    assert torch.equal(rng, torch.get_rng_state())
    assert bool(validated) is (phase == "final")
    assert requested == [phase == "final"]
