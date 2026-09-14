import json

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_search_journal import SearchJournal
from tests.service.test_cnn_resume import _data, _Interrupt
from tests.service.test_cnn_search import context


def test_failed_replace_retains_previous_state_and_removes_temp(tmp_path, monkeypatch):
    from dsnnml.service import cnn_search_journal

    ctx = context(tmp_path / "run", _data(tmp_path / "data.npz"))
    journal = SearchJournal(tmp_path / "journal", ctx)
    original = journal.path.read_bytes()

    def fail(*args):
        raise OSError("injected disk failure")

    monkeypatch.setattr(cnn_search_journal.os, "replace", fail)
    with pytest.raises(OSError, match="disk failure"):
        journal.transition("trial_running", active_trial=1)
    assert journal.path.read_bytes() == original
    assert journal.state["phase"] == "initialized"
    assert not list(journal.attempt.glob("*.tmp"))


def test_failed_journal_update_preserves_cancellation(tmp_path, monkeypatch):
    ctx = context(tmp_path / "run", _data(tmp_path / "data.npz"))
    ctx.cancellation_token = _Interrupt("hpo_before_trial", 1)
    original = SearchJournal.transition

    def transition(self, phase, **updates):
        if phase == "canceled":
            raise OSError("disk unavailable")
        return original(self, phase, **updates)

    monkeypatch.setattr(SearchJournal, "transition", transition)
    with pytest.raises(CancellationRequested) as captured:
        execute_cnn_field(ctx)
    assert captured.value.search_journal_error == "disk unavailable"
    assert not (tmp_path / "run/onnx/blackbox_step.onnx").exists()


def test_new_attempt_does_not_consume_old_progress(tmp_path):
    ctx = context(tmp_path / "run", _data(tmp_path / "data.npz"))
    ctx.cancellation_token = _Interrupt("hpo_after_trial", 1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(ctx)
    old = next((tmp_path / "run/hpo").glob("*/search-state.json"))
    before = old.read_bytes()
    ctx.cancellation_token = None
    result = execute_cnn_field(ctx)
    assert old.read_bytes() == before
    assert len(list((tmp_path / "run/hpo").glob("*/search-state.json"))) == 2
    assert result.outputs["summary"]["resume_status"] == "search_restart"
    assert json.loads(before)["phase"] == "canceled"


def test_changed_completed_candidate_blocks_selection_and_export(tmp_path, monkeypatch):
    import torch

    original = SearchJournal.record_trial

    def record_then_corrupt(self, record, trial_root, **kwargs):
        original(self, record, trial_root, **kwargs)
        if record["trial"] == 2:
            snapshot = self.state["trials"][0]["checkpoint_pointer"]
            pointer = self.attempt / snapshot["path"]
            checkpoint = pointer.parent / snapshot["manifest"]["checkpoint_file"]
            checkpoint.write_bytes(b"corrupted")

    monkeypatch.setattr(SearchJournal, "record_trial", record_then_corrupt)
    exports = []
    monkeypatch.setattr(torch.onnx, "export", lambda *args, **kwargs: exports.append(True))
    ctx = context(tmp_path / "run", _data(tmp_path / "data.npz"))
    with pytest.raises(ValueError, match="checkpoint size mismatch"):
        execute_cnn_field(ctx)
    assert not exports
    assert not (tmp_path / "run/card.json").exists()
    state = json.loads(next((tmp_path / "run/hpo").glob("*/search-state.json")).read_text())
    assert state["phase"] == "failed"
