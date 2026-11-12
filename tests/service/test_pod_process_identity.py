"""Read-only process observations; simulated OS cases are not host acceptance."""

import copy
import os
import subprocess
import sys

import pytest

from dsnnml.service import pod_process_identity as identity


def test_current_process_is_live_and_capture_is_bound():
    captured = identity.capture_pod_process(os.getpid())
    observed = identity.observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])
    assert observed == {"scope": "single_process_only", "status": "running", "reason": "original_process_present"}
    assert captured["identity"]["pid"] == os.getpid()
    assert "MachineGuid" not in str(captured)


def test_owned_child_stopped_after_join_not_just_pid_probe():
    executable = getattr(sys, "_base_executable", sys.executable)
    process = subprocess.Popen([executable, "-B", "-c", "import sys; sys.stdin.buffer.read(1)"],
                               stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    try:
        captured = identity.capture_pod_process(process.pid)
        assert identity.observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])["status"] == "running"
        process.communicate(b"x", timeout=10)
        assert process.returncode == 0
        observed = identity.observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])
        assert observed["status"] == "stopped" and observed["scope"] == "single_process_only"
    finally:
        if process.poll() is None:
            process.kill()  # only the child handle created by this test
            process.wait(timeout=10)
        if process.stdin and not process.stdin.closed:
            process.stdin.close()


@pytest.mark.parametrize("pid", [True, False, 0, -1, 1.5, "1", 2 ** 32, None])
def test_capture_refuses_invalid_pid(pid):
    with pytest.raises(ValueError):
        identity.capture_pod_process(pid)


@pytest.mark.parametrize("field,value", [("pid", 1), ("created", 1), ("contract", "different"), ("scope", {})])
def test_tampered_identity_never_proves_exit(field, value):
    captured = identity.capture_pod_process(os.getpid())
    modified = copy.deepcopy(captured["identity"])
    modified[field] = value
    assert identity.observe_pod_process(modified, expected_sha256=captured["sha256"])["status"] == "unknown"


@pytest.mark.parametrize("digest", [None, "", "0" * 64, "A" * 64, [], True])
def test_no_trusted_digest_no_exit(digest):
    captured = identity.capture_pod_process(os.getpid())
    assert identity.observe_pod_process(captured["identity"], expected_sha256=digest)["status"] == "unknown"


@pytest.mark.parametrize("fault", ["denied", "malformed", "scope_changed", "scope_race"])
def test_unavailable_os_observation_is_unknown(monkeypatch, fault):
    captured = identity.capture_pod_process(os.getpid())
    scope = captured["identity"]["scope"]
    if fault in {"denied", "malformed"}:
        def broken(pid):
            raise PermissionError("simulated access denial") if fault == "denied" else ValueError("bad stat")
        monkeypatch.setattr(identity, "_process", broken)
    elif fault == "scope_changed":
        monkeypatch.setattr(identity, "_local_scope", lambda: {**scope, "different_namespace": True})
    else:
        scopes = iter((scope, {**scope, "different_namespace": True}))
        monkeypatch.setattr(identity, "_local_scope", lambda: next(scopes))
    assert identity.observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])["status"] == "unknown"


@pytest.mark.parametrize("state,reason", [(None, "original_pid_absent"),
    ({"created": 1, "stopped": False}, "pid_reused"),
    ({"created": None, "stopped": True}, "original_process_terminated")])
def test_simulated_pid_reuse_or_exit_refers_only_to_original(monkeypatch, state, reason):
    captured = identity.capture_pod_process(os.getpid())
    if state is not None and state["created"] is None:
        state = {**state, "created": captured["identity"]["created"]}
    monkeypatch.setattr(identity, "_process", lambda pid: state)
    observed = identity.observe_pod_process(captured["identity"], expected_sha256=captured["sha256"])
    assert observed == {"scope": "single_process_only", "status": "stopped", "reason": reason}


@pytest.mark.parametrize("state", [None, {"created": 1, "stopped": True}])
def test_capture_requires_live_process(monkeypatch, state):
    monkeypatch.setattr(identity, "_process", lambda pid: state)
    with pytest.raises(ValueError, match="could not be captured"):
        identity.capture_pod_process(os.getpid())


def test_capture_rejects_scope_changed_during_observation(monkeypatch):
    original = identity._local_scope()
    scopes = iter((original, {**original, "changed": True}))
    monkeypatch.setattr(identity, "_local_scope", lambda: next(scopes))
    with pytest.raises(ValueError, match="could not be captured"):
        identity.capture_pod_process(os.getpid())
