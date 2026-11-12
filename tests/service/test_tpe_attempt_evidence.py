"""Terminal evidence checks do not authorize a source Run or load checkpoints."""

import json

import pytest

from dsnnml.service.tpe_attempt_evidence import inspect_tpe_attempt
from dsnnml.service.tpe_cnn_execution import execute_tpe_cnn_trials
from tests.service.test_tpe_cnn_execution import setup


def failed_attempt(tmp_path, monkeypatch):
    import dsnnml.service.cnn_execution as cnn

    context, spec = setup(tmp_path)
    def fail(*args, **kwargs):
        raise OSError("simulated training failure")
    monkeypatch.setattr(cnn, "execute_cnn_field", fail)
    with pytest.raises(OSError):
        execute_tpe_cnn_trials(context, spec)
    root = context.runtime.local_workspace() / "tpe"
    value = json.loads((root / "attempt-terminal.json").read_text())
    return root, value["identity"], value


def test_real_completed_cpu_attempt_is_evidence_not_retry_permission(tmp_path):
    context, spec = setup(tmp_path)
    result = execute_tpe_cnn_trials(context, spec)
    root = context.runtime.local_workspace() / "tpe"
    evidence = inspect_tpe_attempt(root, result["terminal"]["identity"], context.runtime.run_id)
    assert evidence["phase"] == "trials_completed"
    assert evidence["recovery_authorized"] is False
    assert evidence["charged_seconds"] == result["terminal"]["elapsed_seconds_total"]
    assert evidence["remaining_seconds"] == 120 - evidence["charged_seconds"]
    assert evidence["reserved_epochs"] == 2 and evidence["remaining_epochs"] == 254
    assert evidence["journal_sha256"] == result["journal"]["sha256"]


def test_valid_failure_is_read_only_and_still_needs_authority(tmp_path, monkeypatch):
    root, identity, value = failed_attempt(tmp_path, monkeypatch)
    before = {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    result = inspect_tpe_attempt(root, identity, "run")
    assert result["phase"] == "failed" and result["recovery_authorized"] is False
    assert result["reserved_epochs"] == 1 and result["charged_seconds"] == value["elapsed_seconds_total"]
    assert "direct_failed_run_authority" in result["pending_checks"]
    assert {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize("field,value", [
    ("run_id", "another"), ("identity", "b" * 64), ("recovery_authorized", True),
    ("journal_revision", True), ("journal_sha256", "c" * 64), ("reserved_epochs", 0),
    ("timeout_seconds", 119), ("elapsed_seconds_observed", float("nan")),
    ("elapsed_seconds_total", -1), ("elapsed_seconds_observed", True),
    ("elapsed_seconds_observed", 10**400), ("prior_elapsed_seconds", 1),
    ("phase", "running"), ("phase", "trials_completed"), ("error_type", None),
])
def test_tampered_terminal_fails_closed(tmp_path, monkeypatch, field, value):
    root, identity, terminal = failed_attempt(tmp_path, monkeypatch)
    terminal[field] = value
    (root / "attempt-terminal.json").write_text(json.dumps(terminal))
    with pytest.raises(ValueError):
        inspect_tpe_attempt(root, identity, "run")


@pytest.mark.parametrize("change", ["missing", "duplicate_key", "start_spec", "unrecorded_revision"])
def test_missing_or_mismatched_evidence_never_defaults_to_zero(tmp_path, monkeypatch, change):
    from dsnnml.service.tpe_journal import TPEProposalJournal

    root, identity, terminal = failed_attempt(tmp_path, monkeypatch)
    if change == "missing":
        (root / "attempt-terminal.json").unlink()
    elif change == "duplicate_key":
        raw = (root / "attempt-terminal.json").read_text()
        (root / "attempt-terminal.json").write_text('{"phase":"failed",' + raw[1:])
    elif change == "start_spec":
        path = root / "attempt-start.json"
        value = json.loads(path.read_text())
        value["identity_data"]["spec"]["seed"] += 1
        path.write_text(json.dumps(value))
    else:
        # Even a no-op late revision is not covered by the terminal pin.
        journal = TPEProposalJournal(root / "journal", identity)
        snapshot = journal.read()
        state = {**snapshot["state"], "revision": snapshot["state"]["revision"] + 1,
                 "previous_sha256": snapshot["sha256"]}
        journal._publish(state)
    with pytest.raises(ValueError):
        inspect_tpe_attempt(root, identity, "run")


def test_changed_observation_rejected(tmp_path, monkeypatch):
    import dsnnml.service.tpe_attempt_evidence as evidence

    root, identity, terminal = failed_attempt(tmp_path, monkeypatch)
    original = evidence._read
    calls = []
    def changed(path):
        raw = original(path)
        if path.name == "attempt-terminal.json":
            calls.append(1)
            if len(calls) == 2:
                return raw + b" "
        return raw
    monkeypatch.setattr(evidence, "_read", changed)
    with pytest.raises(ValueError, match="changed"):
        inspect_tpe_attempt(root, identity, "run")


def test_budget_cancellation_propagates_without_file_changes(tmp_path, monkeypatch):
    root, identity, terminal = failed_attempt(tmp_path, monkeypatch)
    class Token:
        def raise_if_requested(self, point):
            raise TimeoutError("caller deadline")
    with pytest.raises(TimeoutError, match="caller deadline"):
        inspect_tpe_attempt(root, identity, "run", cancellation_token=Token())
