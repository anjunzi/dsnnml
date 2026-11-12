"""Real ordinary persistence and training seam; public graph gate remains closed."""

from types import SimpleNamespace

import pytest
import torch

from dsnnml.service.temporal_ordinary_training import train_ordinary_temporal
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.temporal_field_training import prepare_temporal_projection
from tests.training.test_temporal_field_training import dataset


def test_ordinary_first_batch_source_and_owned_checkpoint(tmp_path, monkeypatch):
    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    parameters = dict(epochs=2, batch_size=7, hidden_dims=[4, 4], dropout=.2, checkpoint_interval_batches=1)

    def run(name, source=""):
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        runtime = SimpleNamespace(device="cpu", run_id=name, workspace_path=lambda path: root / path,
                                  sibling_workspace=lambda name: tmp_path / name,
                                  metadata={"temporal_training_id": "same-order", "resume_source_run_id": source})
        context = SimpleNamespace(runtime=runtime, component="LSTMBlackbox", node_id="network", stage_id="train",
                                  execution_fingerprint="a" * 64, envelope=SimpleNamespace(graph_id="temporal"))
        return train_ordinary_temporal(context, data, projection, parameters, lambda _: None)

    baseline, _ = run("baseline")
    original = RunCheckpointStore.save

    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            raise OSError("test ordinary temporal saved first batch")

    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", fail)
        with pytest.raises(OSError, match="first batch"):
            run("source")
    actual, summary = run("retry", "source")
    assert summary["resumed_from_epoch"] == 0 and summary["resumed_from_batch"] == 1
    assert summary["resume_source_job_id"] == "source"
    assert actual.history == baseline.history
    assert all(torch.equal(v, actual.model.state_dict()[k]) for k, v in baseline.model.state_dict().items())
    assert list((tmp_path / "retry/checkpoints/in_progress").glob("*-resume.json"))
    (tmp_path / "missing").mkdir()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("missing source must not train"))
    with pytest.raises(ValueError, match="source epoch integrity failed"):
        run("rejected", "missing")
