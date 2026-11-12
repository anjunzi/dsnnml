"""Synthetic journal/receipt checks only; no model, process or training."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from dsnnml.service.cnn_search_exit_evidence import inspect_supervised_exit
from dsnnml.service.cnn_search_supervision import record_abnormal_exit


@pytest.fixture
def evidence(tmp_path):
    attempt = tmp_path / "hpo" / ("a" * 32)
    attempt.mkdir(parents=True)
    parameters = {"epochs": 2, "hpo": {"max_trials": 1}}
    request = SimpleNamespace(request_id="owned-request",
        runtime=SimpleNamespace(run_id="source", device="cpu", local_workspace=lambda: tmp_path),
        envelope=SimpleNamespace(component="CNNFieldEncoder", node_id="cnn", execution_fingerprint="b" * 64,
                                 parameters=parameters, inputs={}))
    state = dict(schema_version="1.2", kind="cnn_search_progress", run_id="source", node_id="cnn",
        execution_fingerprint="b" * 64, parameters=parameters, inputs={}, device="cpu", phase="trial_running",
        recovery_ready=True, budget_scope="direct_retry_lineage", prior_elapsed_seconds=20.,
        elapsed_seconds_observed=3., elapsed_seconds_total=23., reserved_epochs=4)
    (attempt / "search-state.json").write_text(json.dumps(state), encoding="utf-8")
    record_abnormal_exit(request, 7., 23)
    return request, attempt


def test_budget_replaces_current_observation_without_refund_or_authorization(evidence):
    request, attempt = evidence
    before = {p.name: p.read_bytes() for p in attempt.iterdir()}
    result = inspect_supervised_exit(request, attempt)
    assert result["elapsed_seconds_upper_bound"] == 27.  # Not 7, 23, or 30.
    assert result["reserved_epochs"] == 4 and result["recovery_authorized"] is False
    assert "process_tree_ownership_and_exit" in result["pending_checks"]
    assert before == {p.name: p.read_bytes() for p in attempt.iterdir()}


@pytest.mark.parametrize("fault", ["request", "run", "node", "attempt", "exit_zero", "exit_bool",
    "authority", "digest", "size_bool", "upper", "extra", "duplicate", "oversize", "missing"])
def test_bad_receipt_rejected(evidence, fault):
    request, attempt = evidence
    path = attempt / "supervised-exit.json"
    receipt = json.loads(path.read_bytes())
    changes = {"request": ("request_id", "other"), "run": ("run_id", "other"), "node": ("node_id", "other"),
        "attempt": ("attempt", "c" * 32), "exit_zero": ("exitcode", 0), "exit_bool": ("exitcode", True),
        "authority": ("recovery_authorized", True), "digest": ("journal_sha256", "0" * 64),
        "size_bool": ("journal_size_bytes", True), "upper": ("elapsed_seconds_upper_bound", 2.),
        "extra": ("forged_field", "allowed")}
    if fault in changes:
        key, value = changes[fault]
        receipt[key] = value
        path.write_text(json.dumps(receipt), encoding="utf-8")
    elif fault == "duplicate":
        path.write_text('{"schema_version":"bad",' + json.dumps(receipt)[1:], encoding="utf-8")
    elif fault == "oversize":
        path.write_bytes(b" " * (16 * 1024 + 1))
    else:
        path.unlink()
    with pytest.raises(ValueError):
        inspect_supervised_exit(request, attempt)


@pytest.mark.parametrize("key,value", [("elapsed_seconds_total", 1.), ("prior_elapsed_seconds", -1.),
    ("elapsed_seconds_observed", True), ("reserved_epochs", True), ("reserved_epochs", 257),
    ("phase", "completed"), ("phase", "unknown"), ("recovery_ready", False), ("inputs", {"wrong": {}}),
    ("device", "cuda"), ("budget_scope", "new_run")])
def test_coherent_hash_does_not_replace_budget_or_request_validation(evidence, key, value):
    request, attempt = evidence
    path = attempt / "search-state.json"
    state = json.loads(path.read_bytes())
    state[key] = value
    path.write_text(json.dumps(state), encoding="utf-8")
    receipt_path = attempt / "supervised-exit.json"
    receipt = json.loads(receipt_path.read_bytes())
    receipt.update(journal_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   journal_size_bytes=path.stat().st_size, journal_phase=state["phase"])
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_supervised_exit(request, attempt)


def test_observation_change_and_unowned_attempt_rejected(evidence, monkeypatch):
    from dsnnml.service import cnn_search_exit_evidence as module

    request, attempt = evidence
    with pytest.raises(ValueError):
        inspect_supervised_exit(request, attempt.parent)
    original, count = module._read, []
    def changed(path, limit):
        content = original(path, limit)
        count.append(True)
        return content + b" " if len(count) == 4 else content
    monkeypatch.setattr(module, "_read", changed)
    with pytest.raises(ValueError, match="changed during"):
        inspect_supervised_exit(request, attempt)


@pytest.mark.parametrize("fault", [None, "request", "request_hash", "active", "pid", "exit", "unknown"])
def test_supervised_request_binding_and_tree_fields(evidence, fault):
    request, attempt = evidence
    request.to_json = lambda: '{"original":"owned supervisor request"}'
    (attempt / "supervised-exit.json").unlink()
    tree = dict(backend="windows_job_object", active_processes=0, total_processes=1,
                child_pid=123, supervisor_pid=456, exitcode=23)
    record_abnormal_exit(request, 7., 23, tree_observation=tree)
    path = attempt / "supervised-exit.json"
    receipt = json.loads(path.read_bytes())
    if fault is None:
        result = inspect_supervised_exit(request, attempt)
        assert result["tree_exit_status"] == "observed_empty_owned_job" and not result["recovery_authorized"]
        return
    if fault == "request":
        request.to_json = lambda: '{"original":"different request"}'
    elif fault == "request_hash":
        receipt["request_sha256"] = "0" * 64
    else:
        key, value = {"active": ("active_processes", 1), "pid": ("child_pid", 456),
                      "exit": ("exitcode", 0), "unknown": ("extra", True)}[fault]
        receipt["tree_observation"][key] = value
    path.write_text(json.dumps(receipt), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_supervised_exit(request, attempt)
