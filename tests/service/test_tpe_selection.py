"""Real CPU selection evidence; no export, training or delivery permission."""

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from dsnnml.service.tpe_selection import inspect_tpe_selection
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_cnn_resume import _Interrupt
from tests.service.test_tpe_cnn_execution import setup


@pytest.mark.parametrize("fault", [None, "owner_pin", "checkpoint", "base_parameters", "incomplete"])
def test_selection_revalidates_real_candidates_without_writes(tmp_path, monkeypatch, fault):
    context, spec = setup(tmp_path)
    if fault == "incomplete":
        context.cancellation_token = _Interrupt("cnn_train_batch", 1)
        with pytest.raises(CancellationRequested):
            execute_tpe_cnn_trials(context, spec)
        context.cancellation_token = None
        from dsnnml.service.tpe_cnn_execution import tpe_search_identity
        from dsnnml.service.tpe_journal import TPEProposalJournal

        identity, _ = tpe_search_identity(context, spec, 120, 256)
        snapshot = TPEProposalJournal(context.runtime.local_workspace() / "tpe/journal", identity).read()
    else:
        snapshot = execute_tpe_cnn_trials(context, spec)["journal"]
    pin = snapshot["sha256"]
    if fault == "owner_pin":
        pin = "0" * 64
    elif fault == "checkpoint":
        next((tmp_path / "run/tpe").rglob("*.pt")).write_bytes(b"broken test checkpoint")
    elif fault == "base_parameters":
        from dsnnml.service.tpe_cnn_execution import _with_parameters

        context = _with_parameters(context, {**context.parameters, "epochs": 2})
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    if fault:
        with pytest.raises((ValueError, OSError)):
            inspect_tpe_selection(context, spec, expected_journal_sha256=pin)
    else:
        result = inspect_tpe_selection(context, spec, expected_journal_sha256=pin)
        expected = min(snapshot["state"]["receipts"],
                       key=lambda item: (item["record"]["best_val_loss"], item["record"]["trial"]))
        assert result["selected_receipt"] == expected
        assert result["selected_trial"] == expected["record"]["trial"]
        assert result["selection_value"] == expected["record"]["best_val_loss"]
        assert result["verified_trials"] == [r["record"]["trial"] for r in snapshot["state"]["receipts"]]
        assert not result["training_performed"] and not result["delivery_authorized"]
        assert not result["test_used_for_selection"]
    assert _files(tmp_path) == before


@pytest.mark.parametrize("changed", ["checkpoint", "journal", "data"])
def test_change_after_first_candidate_inspection_rejects_selection(tmp_path, monkeypatch, changed):
    import dsnnml.service.tpe_selection as selection

    context, spec = setup(tmp_path)
    snapshot = execute_tpe_cnn_trials(context, spec)["journal"]
    first = snapshot["state"]["receipts"][0]["checkpoint"]
    root = context.runtime.local_workspace() / "tpe"
    targets = {"checkpoint": (root / first["path"]).parent / first["manifest"]["checkpoint_file"],
               "journal": root / "journal" / f"{snapshot['state']['revision']:04d}.json",
               "data": tmp_path / "data.npz"}
    original = selection.cnn_progress
    calls, after_attack = [], []
    def inspect_then_change(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            targets[changed].write_bytes(b"controlled concurrent evidence change")
            after_attack.append(_files(tmp_path))
        return result
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(selection, "cnn_progress", inspect_then_change)
    with pytest.raises((ValueError, OSError)):
        inspect_tpe_selection(context, spec, expected_journal_sha256=snapshot["sha256"])
    assert len(calls) == 2 and _files(tmp_path) == after_attack[0]


def test_real_duplicate_gap_and_equal_validation_choose_first_proposal(tmp_path, monkeypatch):
    context, spec = setup(tmp_path)
    # Sub-float32 updates keep both real candidates numerically tied. Optuna's
    # fixed startup sequence repeats a choice before drawing the other choice.
    spec.update(space={"lr": [1e-30, 2e-30]}, seed=1, startup_trials=8)
    snapshot = execute_tpe_cnn_trials(context, spec)["journal"]
    records = [receipt["record"] for receipt in snapshot["state"]["receipts"]]
    numbers = [record["trial"] for record in records]
    assert numbers == [1, 3]
    assert snapshot["state"]["history"][1]["kind"] == "duplicate"
    assert records[0]["best_val_loss"] == records[1]["best_val_loss"]
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    selected = inspect_tpe_selection(context, spec, expected_journal_sha256=snapshot["sha256"])
    assert selected["verified_trials"] == [1, 3]
    assert selected["selected_trial"] == 1 and selected["tie_break"] == "earliest_proposal"
    assert _files(tmp_path) == before
