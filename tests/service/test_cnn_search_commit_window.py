"""Synthetic bytes, not torch states: this boundary must not deserialize."""

import hashlib
import json

import pytest

from dsnnml.domain.cnn_search import plan_cnn_search
from dsnnml.service.cnn_search_commit_window import inspect_search_commit_window
from dsnnml.service.cnn_search_evidence import checkpoint_snapshot


@pytest.fixture
def commit_window(tmp_path):
    parameters = {"epochs": 2, "hpo": {"search_space": {"lr": [.001, .002]}, "max_trials": 2,
                  "timeout_seconds": 120, "seed": 9}}
    candidates = plan_cnn_search(parameters)
    state = dict(parameters=parameters, run_id="source", node_id="cnn", execution_fingerprint="b" * 64,
                 reserved_epochs=4, phase="trial_running", trials=[], active_trial=2, active_checkpoint=None)
    stem = hashlib.sha256(b"CNNFieldEncoder\0cnn").hexdigest()[:20]
    for number, params in enumerate(candidates, 1):
        directory = tmp_path / f"trial-{number:03d}/checkpoints/in_progress"
        directory.mkdir(parents=True)
        payload = directory / (stem + "-" + "a" * 32 + ".pt")
        payload.write_bytes(b"not a torch archive")
        fingerprint = hashlib.sha256(json.dumps({"contract": "cnn-search-v1", "parent": state["execution_fingerprint"],
            "parameters": params, "trial": number - 1}, sort_keys=True).encode()).hexdigest()
        manifest = dict(schema_version="1.0", kind="in_progress_training", component="CNNFieldEncoder", node_id="cnn",
            execution_fingerprint=fingerprint, completed_epoch=2 if number == 1 else 1,
            checkpoint_file=payload.name, size_bytes=payload.stat().st_size,
            sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
        (directory / (stem + "-resume.json")).write_text(json.dumps(manifest), encoding="utf-8")
        record = dict(trial=number, parameters=params, checkpoint_pointer=checkpoint_snapshot(
            tmp_path, number, "CNNFieldEncoder", "cnn", 2, require_completed=number == 1))
        if number == 1:
            record.update(best_val_loss=.1, best_epoch=1)
            state["trials"].append(record)
        else:
            state["active_checkpoint"] = record
    return tmp_path, state


def test_linked_completed_and_active_preserve_budget(commit_window):
    attempt, state = commit_window
    before = {str(p): p.read_bytes() for p in attempt.rglob("*") if p.is_file()}
    result = inspect_search_commit_window(attempt, state, 20.)
    assert result["completed_trials"] == 1 and result["active_trial"] == 2
    assert result["planned_total_reserved_epochs"] == 5 and result["remaining_seconds"] == 100.
    assert not result["recovery_authorized"] and len(result["checkpoint_manifest_sha256"]) == 2
    assert before == {str(p): p.read_bytes() for p in attempt.rglob("*") if p.is_file()}


def test_missing_objective_evidence_rejected_before_checkpoint_reads(commit_window, monkeypatch):
    from dsnnml.service import cnn_search_commit_window
    from tests.service.test_cnn_search_objectives import config

    attempt, state = commit_window
    state["parameters"] = config()
    candidates = plan_cnn_search(state["parameters"])
    state["trials"][0]["parameters"] = candidates[0]
    state["active_checkpoint"]["parameters"] = candidates[1]
    monkeypatch.setattr(cnn_search_commit_window, "checkpoint_snapshot",
                        lambda *a, **kw: pytest.fail("missing objective evidence read checkpoint"))
    with pytest.raises(ValueError, match="parameter count evidence"):
        inspect_search_commit_window(attempt, state, 20.)


@pytest.mark.parametrize("fault", ["new_pointer", "corrupt_bytes", "unlinked", "plan", "fingerprint",
    "undercharge", "exhausted_epochs", "exhausted_time", "too_many_bytes", "active_bool"])
def test_commit_gaps_or_unfunded_recovery_rejected(commit_window, fault):
    attempt, state = commit_window
    partial = state["active_checkpoint"]
    pointer = partial["checkpoint_pointer"]
    path = attempt / pointer["path"]
    elapsed = 20.
    if fault == "new_pointer":
        path.write_bytes(path.read_bytes() + b" ")
    elif fault == "corrupt_bytes":
        (path.parent / pointer["manifest"]["checkpoint_file"]).write_bytes(b"bad")
    elif fault == "unlinked":
        state["active_checkpoint"] = None
    elif fault == "plan":
        partial["parameters"]["lr"] = .4
    elif fault == "fingerprint":
        pointer["manifest"]["execution_fingerprint"] = "a" * 64
    elif fault == "undercharge":
        state["reserved_epochs"] = 2
    elif fault == "exhausted_epochs":
        state["reserved_epochs"] = 256
    elif fault == "exhausted_time":
        elapsed = 120.
    elif fault == "too_many_bytes":
        pointer["manifest"]["size_bytes"] = 512 * 1024 * 1024
    else:
        partial["trial"] = True
    with pytest.raises(ValueError):
        inspect_search_commit_window(attempt, state, elapsed)


def test_completed_active_needs_no_replay_charge(commit_window):
    attempt, state = commit_window
    partial = state["active_checkpoint"]
    path = attempt / partial["checkpoint_pointer"]["path"]
    manifest = json.loads(path.read_bytes())
    manifest["completed_epoch"] = 2
    path.write_text(json.dumps(manifest), encoding="utf-8")
    partial["checkpoint_pointer"] = checkpoint_snapshot(attempt, 2, "CNNFieldEncoder", "cnn", 2)
    result = inspect_search_commit_window(attempt, state, 20.)
    assert result["replay_reserved_epochs"] == 0 and result["planned_total_reserved_epochs"] == 4


def test_unplanned_trial_directory_rejected(commit_window):
    attempt, state = commit_window
    (attempt / "trial-003").mkdir()
    with pytest.raises(ValueError, match="unplanned"):
        inspect_search_commit_window(attempt, state, 20.)
