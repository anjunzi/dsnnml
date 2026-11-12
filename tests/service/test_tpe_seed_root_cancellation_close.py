"""Actual cooperative cancellation closure, not hard-stop or public API evidence."""

import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.tpe_seed_root_failure import (
    close_seeded_root_training_cancellation,
    close_seeded_root_training_failure,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


def _cancel_actual_root(context):
    from dsnnml.service import tpe_seed_root_execution as module

    original = module.execute_cnn_field

    class CancelAfterEpoch:
        batches = 0

        def raise_if_requested(self, point):
            if point == "cnn_train_batch":
                self.batches += 1
                if self.batches == 5:
                    raise CancellationRequested("actual root cancellation", point)

    def partial(trial, **kwargs):
        trial.cancellation_token = CancelAfterEpoch()
        return original(trial, **kwargs)

    module.execute_cnn_field = partial
    return module._seeded_root_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU root")
@pytest.mark.parametrize("interruption", [None, "tpe_failure_before_commit", "tpe_failure_before_status_replace"])
def test_canceled_root_closes_and_repairs_only_its_own_status(tmp_path, monkeypatch, interruption):
    repository = registered_root(tmp_path)
    monkeypatch.setattr(execution, "_seeded_root_worker", _cancel_actual_root)
    with pytest.raises(CancellationRequested, match="cnn_train_batch"):
        execution.execute_owned_seeded_root(repository, tmp_path, "run")
    root = tmp_path / "run"
    assert json.loads((root / "tpe/root-terminal.json").read_text())["phase"] == "canceled"
    _forbid_writes(monkeypatch)  # No more training or export may occur during closure.
    before = _files(root)
    with pytest.raises(ValueError, match="terminal differs"):
        close_seeded_root_training_failure(repository, tmp_path, "run", error="not a failure")
    assert _files(root) == before and repository.get_run("run")["status"] == "running"
    receipt = root / "tpe-supervised-exit.json"
    held = receipt.with_suffix(".held")
    receipt.rename(held)
    try:
        with pytest.raises(FileNotFoundError):
            close_seeded_root_training_cancellation(repository, tmp_path, "run", reason="user canceled")
        assert repository.get_run("run")["status"] == "running"
        assert not (root / "seeded-tpe-root-cancellation-completion").exists()
    finally:
        held.rename(receipt)
    if interruption:
        class CancelClose(CancellationToken):
            def raise_if_requested(self, point=None):
                if point == interruption:
                    raise CancellationRequested("close interrupted", point)
                return super().raise_if_requested(point)

        with pytest.raises(CancellationRequested, match="close interrupted"):
            close_seeded_root_training_cancellation(repository, tmp_path, "run", reason="user canceled",
                                                   cancellation_token=CancelClose())
        assert repository.get_run("run")["status"] == (
            "running" if interruption == "tpe_failure_before_commit" else "canceled")
        assert json.loads((root / "status.json").read_text())["status"] == "running"
    final, reused = close_seeded_root_training_cancellation(repository, tmp_path, "run", reason="user canceled")
    assert reused == bool(interruption) and final["status"] == "canceled"
    assert json.loads((root / "status.json").read_text()) == final
    files = _files(root)
    assert close_seeded_root_training_cancellation(repository, tmp_path, "run", reason="user canceled") == (final, True)
    with pytest.raises(ValueError):
        close_seeded_root_training_failure(repository, tmp_path, "run", error="not a failure")
    assert _files(root) == files and repository.get_run("run") == final
    assert not (root / "seeded-tpe-root-failure-completion").exists()
