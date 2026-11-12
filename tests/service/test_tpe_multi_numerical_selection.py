import pytest

from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from dsnnml.service.tpe_selection import inspect_tpe_multi_selection
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_cnn_execution import setup
from tests.training.test_tpe_multi_objective_replay import specification


def test_actual_kernel_counts_drive_parameter_first_selection(tmp_path, monkeypatch):
    context, spec = setup(tmp_path)
    spec.update(version="finite-tpe-multi-objective-replay-v1", space={"kernel_size": [1, 3]},
                multi_objective=specification()["multi_objective"])
    spec["multi_objective"]["selection"]["priority"].reverse()
    snapshot = execute_tpe_cnn_trials(context, spec)["journal"]
    records = [item["record"] for item in snapshot["state"]["receipts"]]
    assert len({item["trainable_parameter_count"] for item in records}) == 2
    expected = min(records, key=lambda item: item["trainable_parameter_count"])
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    result = inspect_tpe_multi_selection(context, spec, expected_journal_sha256=snapshot["sha256"])
    assert result["selected_trial"] == expected["trial"]
    assert result["selected_receipt"]["record"]["parameters"]["kernel_size"] == 1
    assert _files(tmp_path) == before


@pytest.mark.parametrize("fault", [None, "pin", "checkpoint", "data"])
def test_full_vector_selection_revalidates_candidates_no_training(tmp_path, monkeypatch, fault):
    context, spec = setup(tmp_path)
    spec.update(version="finite-tpe-multi-objective-replay-v1",
                multi_objective=specification()["multi_objective"])
    snapshot = execute_tpe_cnn_trials(context, spec)["journal"]
    pin = snapshot["sha256"]
    if fault == "pin":
        pin = "0" * 64
    elif fault == "checkpoint":
        next((tmp_path / "run/tpe").rglob("*.pt")).write_bytes(b"corrupt")
    elif fault == "data":
        (tmp_path / "data.npz").write_bytes(b"corrupt")
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    if fault:
        with pytest.raises((ValueError, OSError)):
            inspect_tpe_multi_selection(context, spec, expected_journal_sha256=pin)
    else:
        result = inspect_tpe_multi_selection(context, spec, expected_journal_sha256=pin)
        assert result["numerical_evidence_verified"] and not result["delivery_authorized"]
        assert not result["training_performed"] and not result["test_used_for_selection"]
        assert len(result["verified_trials"]) == 2
        record = result["selected_receipt"]["record"]
        assert result["selection_values"] == {
            "validation_standardized_mse": record["best_val_loss"],
            "trainable_parameter_count": record["trainable_parameter_count"],
        }
        assert snapshot["state"]["epoch_budget"]["reserved"] == 2
    assert _files(tmp_path) == before


@pytest.mark.parametrize("changed", ["checkpoint", "journal", "data"])
def test_vector_selection_final_recheck_detects_mid_inspection_mutation(tmp_path, monkeypatch, changed):
    import dsnnml.service.tpe_selection as selection

    context, spec = setup(tmp_path)
    spec.update(version="finite-tpe-multi-objective-replay-v1",
                multi_objective=specification()["multi_objective"])
    snapshot = execute_tpe_cnn_trials(context, spec)["journal"]
    root = context.runtime.local_workspace() / "tpe"
    first = snapshot["state"]["receipts"][0]["checkpoint"]
    targets = {
        "checkpoint": (root / first["path"]).parent / first["manifest"]["checkpoint_file"],
        "journal": root / "journal" / f"{snapshot['state']['revision']:04d}.json",
        "data": tmp_path / "data.npz",
    }
    original, calls, after_attack = selection.cnn_progress, [], []

    def inspect_and_change(*args, **kwargs):
        result = original(*args, **kwargs)
        calls.append(True)
        if len(calls) == 2:
            targets[changed].write_bytes(b"mid-inspection mutation")
            after_attack.append(_files(tmp_path))
        return result

    _forbid_writes(monkeypatch)
    monkeypatch.setattr(selection, "cnn_progress", inspect_and_change)
    with pytest.raises((ValueError, OSError)):
        inspect_tpe_multi_selection(context, spec, expected_journal_sha256=snapshot["sha256"])
    assert len(calls) == 2 and _files(tmp_path) == after_attack[0]
