import copy

import pytest
import torch

from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_gnn_candidate_runtime import prepared
from tests.service.test_gnn_candidate_stages import gnn_stage, pod_stage


def test_stage_first_batch_failure_recovers_source_identity(tmp_path, monkeypatch):
    parent, recipe, ref, *_ = prepared(tmp_path)
    recipe["nodes"][1]["parameters"]["checkpoint_interval_batches"] = 1
    before = {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
    source_pod = pod_stage(tmp_path, recipe, ref, run="source")
    original = RunCheckpointStore.save

    def fail_after_save(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("committed first batch")

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail_after_save)
        with pytest.raises(OSError, match="committed first batch"):
            gnn_stage(tmp_path, recipe, ref, source_pod, run="source")
    source = tmp_path / "source/checkpoints/in_progress"
    files = {p: p.read_bytes() for p in source.iterdir() if p.is_file()}
    restored_pod = pod_stage(tmp_path, recipe, ref, run="restored")
    result = gnn_stage(tmp_path, recipe, ref, restored_pod, run="restored", source="source")
    state = result.outputs["stage_state"]
    assert state["resumed_from_epoch"] == 0 and state["resumed_from_batch"] == 1
    assert state["resume_status"] == "restored" and state["resume_source_job_id"] == "source"
    direct_pod = pod_stage(tmp_path, recipe, ref, run="direct")
    direct = gnn_stage(tmp_path, copy.deepcopy(recipe), ref, direct_pod, run="direct")
    actual = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    expected = torch.load(direct.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert actual["history"] == expected["history"]
    assert all(torch.equal(v, expected["state_dict"][k]) for k, v in actual["state_dict"].items())
    assert files == {p: p.read_bytes() for p in source.iterdir() if p.is_file()}
    assert before == {p: p.read_bytes() for p in parent.rglob("*") if p.is_file()}
