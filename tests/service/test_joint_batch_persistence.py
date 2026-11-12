"""Real Joint persistence/training seam, not yet public batch admission."""

import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dsnnml.service.joint_candidate_execution import _train
from dsnnml.service.joint_training import train_joint
from dsnnml.training.joint_candidate_identity import joint_training_evidence
from dsnnml.training.joint_temporal import fit_joint_temporal
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.training.test_joint_batch_resume import setup


def runner(root, kind):
    data, params = setup(root)
    if kind == "candidate":
        parent = fit_joint_temporal(data, dict(params, epochs=1))
        prepared = SimpleNamespace(fit=parent, evidence=joint_training_evidence(data),
            budget=dict(epochs=2, batch_size=7, lr=.001, seed=42, checkpoint_interval_batches=1))
        data = replace(data, snapshots=data.snapshots + np.float32(.2))
    def run(name, source=""):
        folder = root / name
        folder.mkdir(exist_ok=True)
        runtime = SimpleNamespace(device="cpu", run_id=name, local_workspace=lambda: folder,
            workspace_path=lambda p: folder / p, sibling_workspace=lambda n: root / n,
            metadata={"joint_training_id": "same-order", "resume_source_run_id": source})
        context = SimpleNamespace(runtime=runtime, component="JointTemporalField", node_id="joint", stage_id="joint",
            parameters=dict(params, checkpoint_interval_batches=1), execution_fingerprint="a" * 64,
            envelope=SimpleNamespace(graph_id="joint"))
        if kind == "ordinary":
            return train_joint(context, data, lambda _: None)
        result, source = _train(context, {"candidate_id": "candidate"}, source, "b" * 64,
                                prepared, data, lambda _: None)
        return result, {"resumed_from_epoch": result.resumed_from_epoch,
                        "resumed_from_batch": result.resumed_from_batch, "resume_source_job_id": source}
    return run


def hashes(path):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in path.iterdir()}


@pytest.mark.parametrize("kind", ["ordinary", "candidate"])
def test_first_batch_owned_retry_and_terminal_copy(tmp_path, monkeypatch, kind):
    run = runner(tmp_path, kind)
    baseline, _ = run("baseline")
    original = RunCheckpointStore.save
    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("test first joint batch committed")
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail)
        with pytest.raises(OSError, match="joint batch committed"):
            run("source")
    source = tmp_path / "source/checkpoints/in_progress"
    before = hashes(source)
    actual, summary = run("retry", "source")
    assert summary == {"resumed_from_epoch": 0, "resumed_from_batch": 1, "resume_source_job_id": "source",
                       **({"resume_supported": True, "checkpoint_interval_batches": 1} if kind == "ordinary" else {})}
    assert actual.history == baseline.history
    assert all(torch.equal(v, actual.model.state_dict()[k]) for k, v in baseline.model.state_dict().items())
    assert hashes(source) == before
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("terminal must not update"))
    final, summary = run("third", "retry")
    assert summary["resumed_from_epoch"] == 2 and summary["resumed_from_batch"] == 0
    assert summary["resume_source_job_id"] == "retry" and final.history == baseline.history
    assert list((tmp_path / "third/checkpoints/in_progress").glob("*-resume.json"))
    (tmp_path / "missing").mkdir()
    with pytest.raises(ValueError):
        run("rejected", "missing")


@pytest.mark.parametrize("kind,fault", [("ordinary", "counts"), ("candidate", "counts"),
                                        ("candidate", "owner"), ("candidate", "binding")])
def test_candidate_envelope_and_common_counts_fail_closed(tmp_path, monkeypatch, kind, fault):
    run = runner(tmp_path, kind)
    original = RunCheckpointStore.save
    def alter(self, payload, **kwargs):
        if kwargs.get("completed_batches") == 1:
            if fault == "counts":
                kwargs["completed_batches"] = 2
            else:
                payload["owner_run_id" if fault == "owner" else "binding"] = "wrong"
            original(self, payload, **kwargs)
            raise OSError("test malformed envelope committed")
        return original(self, payload, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", alter)
        with pytest.raises(OSError, match="malformed envelope"):
            run("source")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("bad envelope must not update"))
    with pytest.raises(ValueError, match="envelope"):
        run("retry", "source")
