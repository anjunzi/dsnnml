"""Bound test-owned process/connection cleanup without minting authority."""

import json
import sqlite3
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace

import onnx  # noqa: F401 -- qualified native import order
import pytest

from tests.service import test_s3_preparation_delayed_stop as delayed
from tests.service import test_s3_retry as retry
from tests.service import test_s3_service_exit as service_exit
from tests.service.test_s3_rom_modal_transaction_cleanup import observe_connections


@pytest.mark.parametrize("mode", ["normal", "ignores-terminate", "kill-timeout"])
def test_delayed_preparer_cleanup_escalates_and_remains_bounded(tmp_path, monkeypatch, mode):
    class OwnedProcess:
        exitcode = None

        def __init__(self):
            self.events = []

        def start(self):
            pass

        def join(self, timeout=None):
            assert timeout == 5
            self.events.append(("join", timeout))

        def is_alive(self):
            return self.exitcode is None

        def terminate(self):
            self.events.append("terminate")
            if mode == "normal":
                self.exitcode = -15

        def kill(self):
            self.events.append("kill")
            if mode != "kill-timeout":
                self.exitcode = -9

        def close(self):
            if self.is_alive():
                raise ValueError("cannot close live owned process")
            self.events.append("close")

    owned = OwnedProcess()
    # Drive failure before any proof is observed; no real child is launched.
    monkeypatch.setattr(delayed.multiprocessing, "get_context", lambda _: SimpleNamespace(
        Process=lambda **kw: owned, Event=lambda: SimpleNamespace(wait=lambda **kw: False, set=lambda: None)))
    with pytest.raises(AssertionError):
        delayed.test_later_actual_exit_requalifies_source_without_rewriting_negative_closure(tmp_path)
    assert owned.events.count("kill") == (mode != "normal")
    assert ("close" in owned.events) == (mode != "kill-timeout")
    assert owned.events.count(("join", 5)) == (1 if mode == "normal" else 2)


@pytest.mark.parametrize("failure", ["wait", "kill"])
def test_service_exit_closes_observer_even_when_host_cleanup_fails(tmp_path, monkeypatch, failure):
    @dataclass
    class UnusedProfile:
        synthetic: bool = True

    @contextmanager
    def inputs(root):
        request = {"recipe_snapshot": {"nodes": [{"parameters": {}}]},
                   "data_bindings": {"network.training_data": {}}}
        config = SimpleNamespace(materializer=SimpleNamespace(store=SimpleNamespace(profile=UnusedProfile())))
        yield request, config, None, None

    closed, logs, calls = [], [], []

    class Host:
        def poll(self):
            return None

        def wait(self, timeout=None):
            assert timeout == 5
            calls.append("wait")
            raise subprocess.TimeoutExpired("synthetic-host", timeout)

        def kill(self):
            calls.append("kill")
            if failure == "kill":
                raise OSError("synthetic kill failure")

    def start(*args, **kwargs):
        logs.append(kwargs["stdout"])
        (tmp_path / "node.json").write_text(json.dumps({"pid": 123}), encoding="utf-8")
        (tmp_path / "accepted.json").write_text(json.dumps({"job_id": "synthetic"}), encoding="utf-8")
        return Host()

    monkeypatch.setattr(service_exit, "approved_input", inputs)
    monkeypatch.setattr(service_exit.subprocess, "Popen", start)
    monkeypatch.setattr(service_exit, "_await", lambda predicate, timeout: predicate())
    monkeypatch.setattr(service_exit, "_observe_node", lambda pid: (lambda: True, lambda: closed.append(pid)))
    error = subprocess.TimeoutExpired if failure == "wait" else OSError
    with pytest.raises(error):
        service_exit.test_s3_service_exit_stops_node_and_restores_existing_progress(tmp_path, "stop-proof")
    assert closed == [123]
    assert calls == (["wait", "kill", "wait"] if failure == "wait" else ["wait", "kill"])
    assert logs and all(log.closed for log in logs)


@pytest.mark.parametrize("case", ["node", "ancestor", "service"])
def test_recorded_stop_fault_connection_closes_and_retry_is_denied(tmp_path, monkeypatch, case):
    if case == "node":
        target = retry.test_s3_retry_restores_committed_epoch_after_recorded_node_exit
        fault = "stop-proof"
    elif case == "ancestor":
        target = retry.test_s3_multiple_recorded_failures_resume_only_remaining_epoch
        fault = "ancestor-stop-proof"
    else:
        target = service_exit.test_s3_service_exit_stops_node_and_restores_existing_progress
        fault = "stop-proof"
    observed = observe_connections(monkeypatch, sqlite3, "connect", target)
    try:
        target(tmp_path, fault)
        assert len(observed) == 1 and observed[0].closed
    finally:
        for connection in observed:
            connection.close()
