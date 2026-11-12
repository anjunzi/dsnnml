"""Candidate node batch persistence, before public graph admission is enabled."""

import json

import pytest
import torch

from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_temporal_candidate_stages import chain, setup
from tests.service.test_temporal_snapshot import valid_payload  # noqa: F401


def test_first_batch_retry_reports_source_through_decoder(tmp_path, valid_payload, monkeypatch):  # noqa: F811
    recipe, ref = setup(tmp_path, valid_payload)
    recipe["nodes"][1]["parameters"]["checkpoint_interval_batches"] = 1
    baseline = chain(tmp_path / "baseline", recipe, ref)
    original = RunCheckpointStore.save

    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("test temporal candidate first batch saved")

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail)
        with pytest.raises(Exception, match="first batch saved"):
            chain(tmp_path / "source", recipe, ref)
    actual = chain(tmp_path / "retry", recipe, ref, source_id="source")
    summary = actual[-1].outputs["summary"]
    assert summary["resumed_from_epoch"] == 0 and summary["resumed_from_batch"] == 1
    assert summary["resume_source_job_id"] == "source" and summary["checkpoint_interval_batches"] == 1
    card = json.loads((tmp_path / "retry/card.json").read_text())
    assert card["training"]["resumed_from_batch"] == 1
    left = torch.load(baseline[1].artifacts["checkpoint"], weights_only=True)
    right = torch.load(actual[1].artifacts["checkpoint"], weights_only=True)
    from dsnnml.service.temporal_snapshot import validate_temporal_snapshot

    node = recipe["nodes"][1]["node_id"]
    left = validate_temporal_snapshot(left, node_id=node, execution_fingerprint="2" * 64)
    right = validate_temporal_snapshot(right, node_id=node, execution_fingerprint="2" * 64)
    assert left.history == right.history
    assert all(torch.equal(v, right.model.state_dict()[k]) for k, v in left.model.state_dict().items())


def test_final_batch_contract_retry_of_retry_owns_progress(tmp_path, valid_payload, monkeypatch):  # noqa: F811
    from tests.service import test_temporal_candidate_stages as original

    def batch_setup(*args, **kwargs):
        recipe, ref = setup(*args, **kwargs)
        recipe["nodes"][1]["parameters"]["checkpoint_interval_batches"] = 1
        return recipe, ref

    monkeypatch.setattr(original, "setup", batch_setup)
    original.test_native_failure_then_two_final_epoch_retries_keep_owned_progress(tmp_path, valid_payload, monkeypatch)
