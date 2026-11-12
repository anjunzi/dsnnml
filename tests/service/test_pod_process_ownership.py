"""Persistent internal evidence contract; not public recovery admission tests."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.service import pod_process_ownership as ownership


@pytest.fixture
def recorded(tmp_path, monkeypatch):
    # Deterministic OS adapter observations, no simulated result is deployment proof.
    def capture(pid):
        value = {"contract": "pod-process-identity-v1", "scope": {"platform": "fixture"}, "pid": pid, "created": pid}
        return {"identity": value, "sha256": "1" * 64}
    monkeypatch.setattr(ownership, "capture_pod_process", capture)
    monkeypatch.setattr(ownership, "observe_pod_process", lambda value, **kwargs:
                        {"scope": "single_process_only", "status": "stopped", "reason": "fixture"})
    path = tmp_path / "ownership.json"
    binding = dict(run_id="run-one", component="PODProjection", request_sha256="2" * 64)
    reference = ownership.record_pod_ownership(path, **binding, owner_pid=1, run_pid=2, node_pid=3)
    return path, binding, reference


def inspect(recorded, **overrides):
    path, binding, reference = recorded
    values = dict(expected_sha256=reference["sha256"], **binding, owner_must_be_stopped=True)
    values.update(overrides)
    return ownership.inspect_pod_ownership(path, **values)


def test_record_bound_to_trusted_digest_and_no_retry_authority(recorded):
    report = inspect(recorded)
    assert report["status"] == "stopped" and report["retry_authorized"] is False
    assert report["scope"] == "recorded_processes_only"
    assert set(report["processes"]) == {"owner", "run", "node"}


@pytest.mark.parametrize("field,value", [("run_id", "other"), ("component", "PODIdentification"),
    ("request_sha256", "3" * 64), ("expected_sha256", "4" * 64), ("expected_sha256", None),
    ("owner_must_be_stopped", "yes")])
def test_wrong_authority_or_scope_cannot_prove_stopped(recorded, field, value):
    assert inspect(recorded, **{field: value})["status"] == "unknown"


@pytest.mark.parametrize("damage", ["missing", "truncated", "oversized", "replaced"])
def test_damaged_or_missing_record_is_unknown(recorded, damage):
    path, _, _ = recorded
    if damage == "missing":
        path.unlink()  # only this test-created record
    else:
        path.write_bytes({"truncated": b"{", "oversized": b"x" * (ownership.LIMIT + 1),
                          "replaced": b"{}"}[damage])
    assert inspect(recorded)["status"] == "unknown"


@pytest.mark.parametrize("role,state", [("owner", "running"), ("run", "running"), ("node", "running"),
    ("owner", "unknown"), ("run", "unknown"), ("node", "unknown")])
def test_live_or_unknown_process_never_closes_orphan(recorded, monkeypatch, role, state):
    pid = {"owner": 1, "run": 2, "node": 3}[role]
    monkeypatch.setattr(ownership, "observe_pod_process", lambda value, **kwargs:
                        {"status": state if value["pid"] == pid else "stopped", "reason": "fixture"})
    report = inspect(recorded)
    assert report["status"] == state and report["retry_authorized"] is False


def test_alive_service_allowed_only_for_explicit_normal_failure(recorded, monkeypatch):
    monkeypatch.setattr(ownership, "observe_pod_process", lambda value, **kwargs:
                        {"status": "running" if value["pid"] == 1 else "stopped", "reason": "fixture"})
    assert inspect(recorded, owner_must_be_stopped=False)["status"] == "stopped"
    assert inspect(recorded, owner_must_be_stopped=True)["status"] == "running"


def test_record_is_not_overwritten(recorded):
    path, binding, _ = recorded
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        ownership.record_pod_ownership(path, **binding, owner_pid=1, run_pid=2, node_pid=3)
    assert path.read_bytes() == before


def test_duplicate_pid_is_not_independent_ownership(recorded):
    path, binding, _ = recorded
    with pytest.raises(ValueError, match="distinct"):
        ownership.record_pod_ownership(path.with_name("duplicate.json"), **binding, owner_pid=1, node_pid=1)
    assert not path.with_name("duplicate.json").exists()


def test_redirected_record_is_unknown(recorded):
    path, binding, reference = recorded
    redirect = path.with_name("redirect.json")
    try:
        redirect.symlink_to(path)
    except OSError:
        pytest.skip("test account cannot create symbolic links")
    assert ownership.inspect_pod_ownership(redirect, **binding, expected_sha256=reference["sha256"],
                                          owner_must_be_stopped=True)["status"] == "unknown"


def test_real_record_reopens_in_new_interpreter_after_owned_child_exit(tmp_path):
    process = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-B", "-c",
                                "import sys; sys.stdin.buffer.read(1)"], stdin=subprocess.PIPE,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    path = tmp_path / "ownership.json"
    binding = dict(run_id="actual-run", component="PODIdentification", request_sha256="7" * 64)
    try:
        ref = ownership.record_pod_ownership(path, **binding, owner_pid=os.getpid(), node_pid=process.pid)
        args = dict(expected_sha256=ref["sha256"], **binding, owner_must_be_stopped=False)
        assert ownership.inspect_pod_ownership(path, **args)["status"] == "running"
        process.communicate(b"x", timeout=10)
        assert process.returncode == 0
        command = ("import json,sys; from dsnnml.service.pod_process_ownership import inspect_pod_ownership; "
                   "print(json.dumps(inspect_pod_ownership(sys.argv[1], **json.loads(sys.argv[2]))))")
        result = subprocess.run([sys.executable, "-B", "-c", command, str(path), json.dumps(args)],
            cwd=str(Path(__file__).resolve().parents[2]), check=True, timeout=20, capture_output=True, text=True,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        report = json.loads(result.stdout)
        assert report["status"] == "stopped" and report["retry_authorized"] is False
        assert hashlib.sha256(path.read_bytes()).hexdigest() == ref["sha256"]
        assert ownership.inspect_pod_ownership(path, **{**args, "owner_must_be_stopped": True})["status"] == "running"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
