"""Acceptance-tool faults use stand-ins, never a real service or credential."""

import importlib
import subprocess
import sys
from types import SimpleNamespace

import onnx  # noqa: F401 -- qualified native import order
import pytest

from tests.service import minio_publication_acceptance as publication
from tests.service import minio_recovery_acceptance as recovery
from tests.service import s3_socket_acceptance as inputs

CREDENTIALS = {"access_key": "synthetic-access-d62", "secret_key": "synthetic-secret-d62",
               "session_token": "synthetic-token-d62"}


@pytest.mark.parametrize("module", ["minio_" + name + "_acceptance" for name in (
    "identification", "modal_delivery", "projection", "publication", "queue", "rbf", "recovery", "reduction", "rom")]
    + ["s3_socket_acceptance"])
def test_owned_acceptance_helpers_import_without_invoking_main(module):
    assert importlib.import_module("tests.service." + module).__file__


def fake_server(monkeypatch, owner, mode, *, leaked=False):
    calls, logs, reads = [], [], []

    class Process:
        stopped = mode == "startup-exit"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            calls.append("implicit-process-exit")

        def poll(self):
            return 1 if self.stopped else None

        def terminate(self):
            calls.append("terminate")
            if mode == "terminate-error":
                raise OSError("synthetic terminate failure")

        def kill(self):
            calls.append("kill")
            if mode == "kill-error":
                raise OSError("synthetic kill failure")

        def wait(self, timeout=None):
            calls.append(("wait", timeout))
            assert timeout in (15, 5), "unbounded wait entered"
            if (timeout == 15 and mode in {"wait-timeout", "kill-timeout", "kill-error"}
                    or timeout == 5 and mode == "kill-timeout"):
                raise subprocess.TimeoutExpired("synthetic-owned", timeout)
            self.stopped = True
            return 0

    process = Process()

    def start(*args, **kwargs):
        log = kwargs["stdout"]
        logs.append(log)
        log.write(CREDENTIALS["secret_key"].encode() if leaked else b"synthetic clean log")
        log.flush()
        if mode == "start-failure":
            raise OSError("synthetic start failure")
        return process

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def bind(self, address):
            assert address == ("127.0.0.1", 0)

        def getsockname(self):
            return ("127.0.0.1", 12345)

    class Client:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False and kwargs["timeout"] == 5

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, route):
            status = 503 if mode == "readiness-timeout" else 200
            return SimpleNamespace(status_code=status, json=lambda: {"job_id": "source", "jobs": []})

    from pathlib import Path

    original_read = Path.read_bytes

    def observe_read(path):
        if path.name in {"serve.log", "retry-service.log"}:
            reads.append(path)
            assert logs and logs[0].closed, "scan after closing owned log"
        return original_read(path)

    clock = iter((0, 31))
    monkeypatch.setattr(owner.subprocess, "Popen", start)
    monkeypatch.setattr(owner.socket, "socket", Socket)
    monkeypatch.setattr(owner.httpx, "Client", Client)
    monkeypatch.setattr(owner.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(Path, "read_bytes", observe_read)
    return calls, logs, reads


def context(owner, root):
    if owner is publication:
        return owner.publication_api(root, root / "config.json", "0" * 64, CREDENTIALS)
    return owner.socket_api(root / "config.json", "0" * 64, root / "jobs", root / "serve.log",
                            credentials=CREDENTIALS, source_job_id="source")


@pytest.mark.parametrize("owner", [publication, inputs], ids=["publication", "inputs"])
@pytest.mark.parametrize("mode", ["normal", "body-failure", "startup-exit", "readiness-timeout",
                                 "start-failure", "wait-timeout", "kill-timeout", "terminate-error", "kill-error"])
def test_owned_server_cleanup_and_log_check_on_every_exit(tmp_path, monkeypatch, owner, mode):
    calls, logs, reads = fake_server(monkeypatch, owner, mode)
    if mode in {"normal", "wait-timeout"}:
        with context(owner, tmp_path):
            pass
    else:
        with pytest.raises((OSError, AssertionError, RuntimeError, subprocess.TimeoutExpired)):
            with context(owner, tmp_path):
                if mode == "body-failure":
                    raise RuntimeError("synthetic caller failed")
    assert logs and logs[0].closed
    assert len(reads) == 1, "failure log was not checked"
    assert "implicit-process-exit" not in calls, "Popen context may wait without timeout"
    if mode in {"wait-timeout", "kill-timeout"}:
        assert calls == ["terminate", ("wait", 15), "kill", ("wait", 5)]


@pytest.mark.parametrize("owner", [publication, inputs], ids=["publication", "inputs"])
@pytest.mark.parametrize("mode", ["normal", "body-failure", "start-failure", "kill-timeout"])
def test_failure_log_credential_detection_has_redacted_error(tmp_path, monkeypatch, owner, mode):
    fake_server(monkeypatch, owner, mode, leaked=True)
    with pytest.raises(AssertionError, match="credential material") as captured:
        with context(owner, tmp_path):
            if mode == "body-failure":
                raise RuntimeError("synthetic caller failed")
    assert all(value not in str(captured.value) for value in CREDENTIALS.values())
    assert captured.value.__suppress_context__ is True


INVALID = [
    ("TemporalFieldChain", []),
    ("TemporalFieldChain", ["--network-http", "--owner-exit"]),
    ("TemporalFieldChain", ["--network-http", "--extra-failed-generation"]),
    ("ModalTruncationCompensator", ["--owner-exit"]),
    ("SACAgent", ["--owner-exit"]),
    ("SACAgent", ["--extra-failed-generation"]),
] + [(component, flags) for component in ("PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer")
     for flags in ([], ["--network-http", "--owner-exit"], ["--network-http", "--extra-failed-generation"])]


def invoke_main(monkeypatch, tmp_path, component, flags, verify):
    monkeypatch.setattr(recovery, "verify", verify)
    monkeypatch.setattr(sys, "argv", ["owned-acceptance", "--config-root", str(tmp_path / "absent"),
        "--output", str(tmp_path / "never-created"), "--prefix", "acceptance/http-d62-unused",
        "--expected-image", "not-an-image", "--component", component, "--run-minimal-cpu", *flags])
    recovery.main()


@pytest.mark.parametrize("component,flags", INVALID)
def test_recovery_cli_rejects_incompatible_mode_before_bootstrap(tmp_path, monkeypatch, component, flags):
    calls = []

    def forbidden(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("bootstrap must not run")

    with pytest.raises(SystemExit) as captured:
        invoke_main(monkeypatch, tmp_path, component, flags, forbidden)
    assert captured.value.code == 1
    assert not calls, "incompatible scenario reached upload/normal training bootstrap"
    assert not (tmp_path / "never-created").exists()


@pytest.mark.parametrize("component,flags", [
    ("LSTMBlackbox", []), ("LSTMBlackbox", ["--network-http", "--owner-exit", "--extra-failed-generation"]),
    ("SACAgent", ["--network-http"]), ("ModalTruncationCompensator", ["--network-http"]),
    *[(component, ["--network-http"]) for component in
      ("TemporalFieldChain", "PODReducer", "DMDReducer", "KrylovReducer", "BalancedTruncationReducer")],
])
def test_qualified_recovery_cli_preserves_existing_dispatch(tmp_path, monkeypatch, component, flags):
    calls = []

    def observe(**kwargs):
        calls.append(kwargs)
        return {"status": "passed", "recovery": {"checks": []}}

    invoke_main(monkeypatch, tmp_path, component, flags, observe)
    assert len(calls) == 1 and calls[0]["component"] == component
    assert calls[0]["recovery_verifier"].keywords == dict(
        network="--network-http" in flags, owner_exit="--owner-exit" in flags,
        extra_generation="--extra-failed-generation" in flags)
