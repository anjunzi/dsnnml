import json
import subprocess
from types import SimpleNamespace

import pytest

from scripts import probe_gpu_memory as gpu

ROW = "GPU-test, Test GPU, 6144, 0, 5996\n"


def fake_query(monkeypatch, results):
    pending = iter(results)

    def run(command, **kwargs):
        assert command == gpu.COMMAND
        assert kwargs["timeout"] == 5
        assert kwargs["check"] is True
        result = next(pending)
        if isinstance(result, Exception):
            raise result
        return SimpleNamespace(stdout=result)

    monkeypatch.setattr(gpu.subprocess, "run", run)
    monkeypatch.setattr(gpu.time, "sleep", lambda seconds: None)


def test_preserves_independent_driver_values_and_quoted_name():
    device = gpu.parse_devices('GPU-test, "Test, GPU", 6144, 0, 5996')[0]
    assert device["used_mib"] == 0
    assert device["total_mib"] == 6144
    assert device["free_mib"] == 5996


@pytest.mark.parametrize("output", ["", "bad", ROW + ROW,
    "GPU-a, GPU, NaN, 1, 2", "GPU-a, GPU, 1, -1, 2",
    "GPU-a, GPU, 1, inf, 2", "invalid, GPU, 1, 2, 3"])
def test_rejects_invalid_query(output):
    with pytest.raises(ValueError):
        gpu.parse_devices(output)


@pytest.mark.parametrize("samples,interval", [(0, 1), (601, 1), (True, 1),
    (1, 0), (1, 61), (1, float("nan")), (1, True)])
def test_invalid_limits_do_not_launch_command(monkeypatch, samples, interval):
    fake_query(monkeypatch, [])
    report = gpu.probe(samples, interval)
    assert report["status"] == "failed"
    assert report["observations"] == []


def test_aggregate_by_uuid_not_query_order(monkeypatch):
    other = "GPU-other, Other GPU, 500, 20, 480\n"
    fake_query(monkeypatch, [ROW + other, other + ROW.replace(", 0,", ", 100,")])
    report = gpu.probe(2)
    assert report["status"] == "complete"
    assert report["devices"][0]["max_observed_used_mib"] == 100
    assert report["devices"][1]["max_observed_used_mib"] == 20


@pytest.mark.parametrize("missing", sorted(gpu.MISSING))
def test_missing_is_not_zero(monkeypatch, missing):
    fake_query(monkeypatch, [ROW.replace(", 0,", ", " + missing + ",")])
    report = gpu.probe(1)
    assert report["status"] == "partial"
    assert report["devices"][0]["max_observed_used_mib"] is None
    assert report["devices"][0]["missing_memory_samples"] == 1


@pytest.mark.parametrize("error", [FileNotFoundError("no tool"),
    subprocess.TimeoutExpired(gpu.COMMAND, 5),
    subprocess.CalledProcessError(1, gpu.COMMAND), ValueError("parse failure")])
def test_failure_preserves_evidence(monkeypatch, error):
    fake_query(monkeypatch, [ROW, error])
    report = gpu.probe(2)
    assert report["status"] == "failed"
    assert len(report["observations"]) == 1
    assert report["devices"][0]["observed_samples"] == 1


def test_changed_device_set_fails_and_keeps_raw_observation(monkeypatch):
    fake_query(monkeypatch, [ROW, ROW.replace("GPU-test", "GPU-other")])
    report = gpu.probe(2)
    assert report["status"] == "failed"
    assert len(report["observations"]) == 2
    assert "device set changed" in report["error"]["message"]


@pytest.mark.parametrize("row,exit_code", [(ROW, 0),
    (ROW.replace(", 0,", ", N/A,"), 1), ("invalid", 1)])
def test_cli_status(monkeypatch, capsys, row, exit_code):
    fake_query(monkeypatch, [row])
    assert gpu.main(["--samples", "1"]) == exit_code
    assert json.loads(capsys.readouterr().out)["scope"].startswith("whole_gpu")


def test_cli_nan_is_valid_json(monkeypatch, capsys):
    fake_query(monkeypatch, [])
    assert gpu.main(["--interval", "nan"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["interval_seconds"] is None
