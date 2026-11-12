"""Internal Trainer batch recovery with real LSTM dropout, at most two CPU epochs."""

import json

import pytest
import torch
from torch.utils.data import DataLoader

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import Trainer
from tests.training.test_blackbox_exact_resume import setup

pytestmark = pytest.mark.filterwarnings("error:Detected call of:UserWarning")


def run(root, *, source=None, boundary=0, interval=1, batch_size=4, early_stop=False, final_interrupt=False):
    model, train, validation, config = setup(root, dedicated=True)
    if early_stop:
        config.early_stopping_patience = 1
        config.early_stopping_min_delta = 1e6
    train = DataLoader(train.dataset, batch_size=batch_size, shuffle=True, generator=train.generator)

    class Store(RunCheckpointStore):
        def clear(self):
            self.final, status = self.load(self.root)
            assert status == "restored"
            super().clear()

    store = Store(root / "progress", component="LSTMBlackbox", node_id="network",
                  execution_fingerprint="internal-batch", run_id=root.name)

    class Interrupt:
        seen = 0

        def raise_if_requested(self, point):
            if final_interrupt and point == "trainer_complete":
                raise CancellationRequested("test finalization", point)
            if point == "trainer_batch_complete":
                self.seen += 1
                if self.seen == boundary:
                    raise CancellationRequested("test batch", point)

    result = Trainer(config).fit(
        model, train, validation, resume_store=store, exact_cpu_resume=True,
        checkpoint_interval_batches=interval, cancellation_token=Interrupt(),
        resume_source_root=source / "progress" if source else None,
        resume_source_job_id=source.name if source else "", require_resume=source is not None,
        data_fingerprint={"data": "fixed"},
    )
    return result, store.final


@pytest.mark.parametrize("boundary", [1, 3, 4, 6])
def test_batch_boundary_resumes_exact_dropout_history_and_selection(tmp_path, boundary):
    expected_result, expected = run(tmp_path / "full")
    source = tmp_path / "source"
    with pytest.raises(CancellationRequested):
        run(source, boundary=boundary)
    before = {p: p.read_bytes() for p in (source / "progress").iterdir()}
    result, actual = run(tmp_path / "target", source=source)
    assert result.resumed_from_epoch == (boundary - 1) // 3
    assert result.resumed_from_batch == (boundary - 1) % 3 + 1
    assert result.resume_source_job_id == "source"
    assert result.history == expected_result.history
    assert result.best_epoch == expected_result.best_epoch
    for name in ("model_state_dict", "best_state_dict"):
        assert all(torch.equal(value, actual[name][key]) for key, value in expected[name].items())
    assert actual["scheduler_state_dict"] == expected["scheduler_state_dict"]
    assert before == {p: p.read_bytes() for p in (source / "progress").iterdir()}


@pytest.mark.parametrize("boundary", [1, 2, 3, 4])
def test_tail_batch_and_interval_two_match_continuous(tmp_path, boundary):
    expected, _ = run(tmp_path / "full", interval=2, batch_size=5)
    source = tmp_path / "source"
    with pytest.raises(CancellationRequested):
        run(source, boundary=boundary, interval=2, batch_size=5)
    actual, _ = run(tmp_path / "target", source=source, interval=2, batch_size=5)
    assert actual.history == expected.history
    assert actual.best_val_loss == expected.best_val_loss


def test_early_stopping_state_recovers_without_another_optimizer_update(tmp_path, monkeypatch):
    expected, _ = run(tmp_path / "full", early_stop=True)
    source = tmp_path / "source"
    with pytest.raises(CancellationRequested):
        run(source, early_stop=True, final_interrupt=True)

    def forbidden(*args, **kwargs):
        pytest.fail("terminal early stopping must not run another update")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    actual, payload = run(tmp_path / "target", source=source, early_stop=True)
    assert payload["stopped_early"] is True
    assert payload["patience_left"] == 0
    assert actual.resumed_from_epoch == 2
    assert actual.history == expected.history
    assert actual.best_epoch == expected.best_epoch == 1


@pytest.mark.parametrize("fault", ["missing", "bytes", "interval", "state"])
def test_bad_direct_batch_source_rejected_before_optimizer_update(tmp_path, monkeypatch, fault):
    source = tmp_path / "source"
    with pytest.raises(CancellationRequested):
        run(source, boundary=1)
    root = source / "progress"
    manifest_path = next(root.glob("*-resume.json"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if fault == "missing":
        manifest_path.unlink()
    elif fault == "bytes":
        (root / manifest["checkpoint_file"]).write_bytes(b"bad-test-checkpoint")
    elif fault == "state":
        store = RunCheckpointStore(root, component="LSTMBlackbox", node_id="network",
                                   execution_fingerprint="internal-batch", run_id="source")
        payload, status = store.load(root)
        assert status == "restored"
        payload["batch_progress"]["train_total"] = -1
        store.save(payload, completed_epoch=0, completed_batches=1)
    before = {p: p.read_bytes() for p in root.iterdir()}

    def forbidden(*args, **kwargs):
        pytest.fail("bad source must not silently restart training")

    monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
    with pytest.raises(ValueError, match="required resume rejected"):
        run(tmp_path / "target", source=source, interval=2 if fault == "interval" else 1)
    assert before == {p: p.read_bytes() for p in root.iterdir()}
