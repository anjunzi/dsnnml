"""Gate orchestration only; native runtime compatibility is checked by its CLI."""

import json
import subprocess

import pytest

from scripts import verify_native_imports as gate


def test_each_order_uses_fresh_isolated_target_interpreter(monkeypatch):
    calls = []

    def run(command, **options):
        calls.append(command)
        assert command[:4] == [gate.sys.executable, "-I", "-B", "-c"]
        assert options["stdin"] == subprocess.DEVNULL
        assert options["timeout"] == 3 and options["check"] is False
        assert "env" not in options and "shell" not in options
        value = gate.MARKER + json.dumps({"completed": command[5:]})
        return subprocess.CompletedProcess(command, 0, stdout=value.encode(), stderr=b"")

    monkeypatch.setattr(gate.subprocess, "run", run)
    report = gate.verify(3)
    assert report["passed"] and len(calls) == len(gate.ORDERS)
    assert not report["training_performed"] and not report["deployment_verified"]
    assert not report["environment_modified"]


@pytest.mark.parametrize("fault", ["crash", "timeout", "start", "missing", "duplicate", "incomplete", "import"])
def test_failure_cannot_be_reported_as_success(monkeypatch, fault):
    def run(command, **options):
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, 3)
        if fault == "start":
            raise OSError("private path")
        payload = {"completed": command[5:]}
        if fault == "incomplete":
            payload = {"completed": []}
        elif fault == "import":
            payload = {"completed": [], "failed_module": command[5], "error_type": "ImportError"}
        raw = (gate.MARKER + json.dumps(payload) + "\n").encode()
        if fault == "missing":
            raw = b""
        elif fault == "duplicate":
            raw *= 2
        return subprocess.CompletedProcess(command, 1 if fault in {"crash", "import"} else 0,
                                           stdout=raw, stderr=b"private diagnostic path")

    monkeypatch.setattr(gate.subprocess, "run", run)
    report = gate.verify(3)
    assert not report["passed"]
    assert all(row["status"] == "failed" for row in report["results"])
    assert "private" not in json.dumps(report)


@pytest.mark.parametrize("timeout", [True, 0, 61, 1.5])
def test_bad_timeout_rejected_before_process(monkeypatch, timeout):
    monkeypatch.setattr(gate.subprocess, "run", lambda *a, **k: pytest.fail("started"))
    with pytest.raises(ValueError):
        gate.verify(timeout)


def test_cli_exit_is_gate_verdict(monkeypatch, capsys):
    monkeypatch.setattr(gate, "verify", lambda timeout: {"passed": False})
    assert gate.main([]) == 1
    assert json.loads(capsys.readouterr().out) == {"passed": False}


@pytest.mark.parametrize("error_type", [[], {}, ["ImportError"]])
def test_malformed_error_type_is_rejected_without_crashing(monkeypatch, error_type):
    def run(command, **options):
        raw = gate.MARKER + json.dumps({
            "completed": [], "failed_module": command[5], "error_type": error_type,
        })
        return subprocess.CompletedProcess(command, 1, stdout=raw.encode(), stderr=b"")

    monkeypatch.setattr(gate.subprocess, "run", run)
    report = gate.verify(3)
    assert not report["passed"]
    assert len(report["results"]) == len(gate.ORDERS)
    assert all(row["reason"] == "import_or_process_failed" for row in report["results"])
    assert all("error_type" not in row for row in report["results"])
