"""Real abnormal root exits with no invented terminal or training progress."""

import json
import os

import pytest

from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_interruption
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


def _exit_before_training(context):
    os._exit(85)


def _zero_exit_before_training(context):
    os._exit(0)


def _exit_after_epoch(context):
    from dsnnml.service import tpe_seed_root_execution as module

    original = module.execute_cnn_field

    class ExitAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    os._exit(85)

    def partial(trial, **kwargs):
        trial.cancellation_token = ExitAfterEpoch()
        return original(trial, **kwargs)

    module.execute_cnn_field = partial
    return module._seeded_root_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows process exit")
@pytest.mark.parametrize("mode", ["before", "partial", "zero", "unexpected_terminal"])
def test_abnormal_exit_closes_without_inventing_progress(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    worker = _exit_after_epoch if mode == "partial" else (
        _zero_exit_before_training if mode == "zero" else _exit_before_training)
    monkeypatch.setattr(execution, "_seeded_root_worker", worker)
    with pytest.raises(NodeExecutionError):
        execution.execute_owned_seeded_root(repository, tmp_path, "run")
    root = tmp_path / "run"
    _forbid_writes(monkeypatch)
    assert not (root / "tpe/root-terminal.json").exists()
    if mode == "unexpected_terminal":
        (root / "tpe").mkdir()
        (root / "tpe/root-terminal.json").write_text("{}")
    before = _files(root)
    if mode in {"zero", "unexpected_terminal"}:
        with pytest.raises(ValueError, match="abnormal owned stop|existing terminal"):
            close_seeded_root_training_interruption(repository, tmp_path, "run", error="worker exited")
        assert repository.get_run("run")["status"] == "running" and _files(root) == before
        return
    receipt = root / "tpe-supervised-exit.json"
    held = receipt.with_suffix(".held")
    receipt.rename(held)
    try:
        with pytest.raises(FileNotFoundError):
            close_seeded_root_training_interruption(repository, tmp_path, "run", error="worker exited")
        assert repository.get_run("run")["status"] == "running"
    finally:
        held.rename(receipt)
    final, reused = close_seeded_root_training_interruption(repository, tmp_path, "run", error="worker exited")
    assert final["status"] == "failed" and not reused
    entry = json.loads((root / "seeded-tpe-root-interruption-completion/entry.json").read_text())
    assert entry["evidence"]["phase"] == "interrupted"
    assert entry["evidence"]["reserved_epochs"] == (2 if mode == "partial" else None)
    assert entry["evidence"]["recovery_authorized"] is False
    assert not (root / "tpe/root-terminal.json").exists()
    files = _files(root)
    assert close_seeded_root_training_interruption(repository, tmp_path, "run", error="worker exited") == (final, True)
    assert _files(root) == files and repository.get_run("run") == final
    for name, content in before.items():
        if name != "status.json":
            assert files[name] == content
