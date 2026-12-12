"""Final delivery must not lose either earlier unstarted failed phase."""

import json
from pathlib import Path

import onnx  # noqa: F401 -- native import order; isort: skip

import pytest
import torch

from dsnnml.service.job_manager import RecoveryStopUnverifiedError
from tests.service.test_s3_rbf_stage import snapshot
from tests.service.test_temporal_repeated_phase_training import (
    deliver_retry,
    trained_delivery_failure,
)


@pytest.fixture(scope="module")
def failed_source(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        return trained_delivery_failure(tmp_path_factory.mktemp("mixed-final-card-source"), patch)


@pytest.mark.parametrize("ancestor", ["source", "pending-child"])
def test_final_card_write_rechecks_each_unstarted_ancestor(failed_source, monkeypatch, ancestor):
    _, jobs, repository, parent_id = failed_source
    run_id = "final-change-" + ancestor
    root = jobs / run_id
    pointer = next((jobs / ancestor / "stages").glob("*.json"))
    saved = pointer.read_bytes()
    before = {name: snapshot(jobs / name) for name in ("source", "pending-child", parent_id)}
    parent = torch.load(next((jobs / parent_id / "checkpoints/in_progress").glob("*.pt")),
                        map_location="cpu", weights_only=True)
    original, changed = Path.write_text, []

    def written(path, data, *args, **kwargs):
        result = original(path, data, *args, **kwargs)
        if path == root / "card.json" and "model_contract" in json.loads(data) and not changed:
            pointer.write_bytes(saved + b" ")
            changed.append({name: snapshot(jobs / name) for name in before})
        return result

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "write_text", written)
            with pytest.raises(RecoveryStopUnverifiedError):
                deliver_retry(failed_source, run_id)
        assert len(changed) == 1 and pointer.read_bytes() == saved + b" "
        assert all(snapshot(jobs / name) == files for name, files in changed[0].items())
        assert repository.get_run(run_id)["status"] == "failed"
        assert (root / "onnx/blackbox_step.onnx").is_file() and (root / "card.json").is_file()
        child = torch.load(next((root / "checkpoints/in_progress").glob("*.pt")),
                           map_location="cpu", weights_only=True)
        assert child["completed_epoch"] == parent["completed_epoch"] == 2
        assert child["ordinary_state"]["history"] == parent["ordinary_state"]["history"]
        for name, value in parent["ordinary_state"]["best_state_dict"].items():
            assert torch.equal(child["ordinary_state"]["best_state_dict"][name], value)
    finally:
        pointer.write_bytes(saved)  # Restore only this test's deliberate byte injection.
    assert all(snapshot(jobs / name) == files for name, files in before.items())
