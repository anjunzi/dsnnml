"""Real ordinary SAC service persistence; no public step admission yet."""

from types import SimpleNamespace

import pytest
import torch

from dsnnml.models.drl.sac import SACAgent
from dsnnml.service.sac_training import train_sac
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.training.test_sac_step_resume import case as case  # noqa: F401


def runner(root, case):
    data, params, _, _ = case
    def run(name, source=""):
        folder = root / name
        folder.mkdir(exist_ok=True)
        runtime = SimpleNamespace(device="cpu", run_id=name, workspace_path=lambda p: folder / p,
            sibling_workspace=lambda n: root / n,
            metadata={"sac_training_id": "owned-order", "resume_source_run_id": source})
        context = SimpleNamespace(runtime=runtime, component="SACAgent", node_id="sac", stage_id="sac",
            parameters=params, execution_fingerprint="a" * 64, envelope=SimpleNamespace(graph_id="sac"))
        return train_sac(context, data, lambda _: None, checkpoint_interval_steps=1)
    return run


def progress_bytes(root):
    return {path.name: path.read_bytes() for path in root.iterdir()}


def test_first_step_and_terminal_owned_progress(case, tmp_path, monkeypatch):  # noqa: F811
    run = runner(tmp_path, case)
    expected, before = run("baseline")
    original = RunCheckpointStore.save
    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("test SAC complete step committed")
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail)
        with pytest.raises(OSError, match="step committed"):
            run("source")
    origin = tmp_path / "source/checkpoints/in_progress"
    source_before = progress_bytes(origin)
    actual, after = run("retry", "source")
    assert after["resumed_from_episode"] == 0 and after["resumed_from_step"] == 1
    assert after["resume_source_job_id"] == "source"
    for key in ("history", "updates", "best_episode", "test"):
        assert after[key] == before[key]
    assert all(torch.equal(value, actual.state_dict()[key]) for key, value in expected.state_dict().items())
    assert progress_bytes(origin) == source_before
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("terminal must not update"))
    _, terminal = run("third", "retry")
    assert terminal["resumed_from_episode"] == 2 and terminal["resumed_from_step"] == 0
    assert terminal["resume_source_job_id"] == "retry"
    assert list((tmp_path / "third/checkpoints/in_progress").glob("*-resume.json"))
    with pytest.raises(ValueError):
        run("missing-target", "missing-source")


@pytest.mark.parametrize("fault", ["count", "bool", "interval"])
def test_envelope_rejected_before_update(case, tmp_path, monkeypatch, fault):  # noqa: F811
    run = runner(tmp_path, case)
    original = RunCheckpointStore.save
    def alter(self, payload, **kwargs):
        if kwargs.get("completed_batches") == 1:
            if fault == "count":
                kwargs["completed_batches"] = 2
            elif fault == "bool":
                payload["sac_state"]["completed_steps"] = True
            else:
                payload["sac_state"]["checkpoint_interval_steps"] = 2
            original(self, payload, **kwargs)
            raise OSError("test invalid envelope saved")
        return original(self, payload, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", alter)
        with pytest.raises(OSError, match="envelope saved"):
            run("source")
    monkeypatch.setattr(SACAgent, "update", lambda *a, **k: pytest.fail("invalid source must not update"))
    with pytest.raises(ValueError, match="envelope"):
        run("retry", "source")
