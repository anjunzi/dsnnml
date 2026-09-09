from __future__ import annotations

import json
import multiprocessing
import os
import socket
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from urllib.parse import urlparse

import pytest

from scripts.verify_cnn_api_scheduling import confirmed_overlap, verify
from tests.service.test_cnn_api import _dataset, _request


def native_resources():
    if os.name == "nt":
        from scripts._windows_job_resources import OwnedJobResources
        return OwnedJobResources()
    if sys.platform.startswith("linux"):
        from scripts._linux_process_resources import OwnedLinuxResources
        return OwnedLinuxResources()
    return None


@pytest.mark.parametrize("windows, expected", [
    ([], 0), ([[(0, 1)], [(0, 1)]], 0),
    ([[(0, 1), (4, 5)], [(2, 3), (6, 7)]], 1),
    ([[(0, 1), (2, 3)], [(3, 4), (5, 6)]], 0),
    ([[(0, 3), (4, 5)], [(1, 2), (2, 3)]], 0),
])
def test_overlap_uses_conservative_nonatomic_poll_bounds(windows, expected):
    assert confirmed_overlap(windows) == expected


@pytest.mark.parametrize("kwargs", [
    {"max_workers": 0}, {"max_workers": True}, {"epochs": 1}, {"epochs": 101},
    {"timeout": False}, {"timeout": float("nan")},
])
def test_invalid_configuration_precedes_file_access(tmp_path, kwargs):
    with pytest.raises(ValueError):
        verify(tmp_path / "missing", tmp_path / "jobs", **kwargs)


@pytest.mark.parametrize("slots", [1, 2])
def test_real_api_scheduling_and_owned_server_cleanup(tmp_path, slots):
    path = tmp_path / "data.npz"
    _dataset(path)
    request = tmp_path / "order.json"
    request.write_text(json.dumps(_request(path)), encoding="utf-8")
    baseline = {p.pid for p in multiprocessing.active_children()}
    resources = native_resources()
    result = verify(request, tmp_path / "jobs", max_workers=slots, epochs=4, resources=resources)
    assert len({item["job_id"] for item in result["deliveries"]}) == 2
    assert all(item["onnx_bytes"] > 0 for item in result["deliveries"])
    if slots == 1:
        assert result["confirmed_run_overlap_seconds"] == 0
    address = urlparse(result["service_url"])
    with socket.socket() as connection:
        connection.settimeout(0.5)
        assert connection.connect_ex((address.hostname, address.port)) != 0
    assert {p.pid for p in multiprocessing.active_children()} <= baseline
    if resources is not None and os.name == "nt":
        report = resources.report()
        assert report["status"] == "complete", report
        assert report["final"]["active_processes"] == 0
        assert report["final"]["job_peak_commit_bytes"] > 0
        assert report["final"]["cpu_user_seconds"] > 0
        assert report["final"]["total_processes"] >= 5
        assert report["sample_count"] > 2
    elif resources is not None:
        report = resources.report()
        assert report["status"] == "complete", report
        assert report["final"]["observed_live_processes"] == 0
        assert report["max_sampled_rss_sum_bytes"] > 0
        assert report["observed_identities"] >= 3


@pytest.mark.parametrize("second_submit_fails", [False, True])
def test_error_cancels_every_accepted_run_and_exits_owned_context(tmp_path, monkeypatch, second_submit_fails):
    from scripts import verify_cnn_api_scheduling as script

    request = tmp_path / "order.json"
    request.write_text(json.dumps(_request(tmp_path / "unused.npz")), encoding="utf-8")
    accepted, canceled, exited = [], [], []

    class Client:
        def post(self, path, **kwargs):
            if path.endswith("/cancel"):
                canceled.append(path)
                raise RuntimeError("cancel transport unavailable")
            if accepted and second_submit_fails:
                raise RuntimeError("submit transport unavailable")
            job = str(len(accepted))
            accepted.append(job)
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"job_id": job})

    @contextmanager
    def client(*args, **kwargs):
        try:
            yield Client(), {}
        finally:
            exited.append(True)

    ticks = iter([0, 2])
    monkeypatch.setattr(script, "smoke_client", client)
    monkeypatch.setattr(script.time, "monotonic", lambda: next(ticks))
    with pytest.raises(RuntimeError if second_submit_fails else TimeoutError):
        verify(request, tmp_path / "jobs", timeout=1)
    assert canceled == [f"/jobs/{job}/cancel" for job in accepted]
    assert exited == [True]


@pytest.mark.parametrize("slots", [0, 3, True])
def test_smoke_transport_rejects_invalid_slots(tmp_path, slots):
    from scripts._smoke_http import smoke_client

    with pytest.raises(ValueError, match="max_workers"):
        with smoke_client(tmp_path, 10, "http", max_workers=slots):
            pytest.fail("must not start")


def test_cli_preserves_failure_as_json_and_nonzero_exit(monkeypatch, capsys):
    from scripts import verify_cnn_api_scheduling as script

    def fail(*args, **kwargs):
        raise RuntimeError("worker exited without a response")

    monkeypatch.setattr(script.sys, "argv", ["probe"])
    monkeypatch.setattr(script, "verify", fail)
    assert script.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "failed" and report["error_type"] == "RuntimeError"
    assert "without a response" in report["error"]


def test_real_failed_two_slot_run_stops_owned_processes(tmp_path):
    path = tmp_path / "data.npz"
    _dataset(path)
    order = _request(path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["grid_width"] = 6
    request = tmp_path / "order.json"
    request.write_text(json.dumps(order), encoding="utf-8")
    baseline = {p.pid for p in multiprocessing.active_children()}
    resources = native_resources()
    with pytest.raises(RuntimeError, match="CNN Run"):
        verify(request, tmp_path / "jobs", max_workers=2, epochs=2, resources=resources)
    assert {p.pid for p in multiprocessing.active_children()} <= baseline
    if resources is not None:
        assert resources.report()["status"] == "complete"
        field = "active_processes" if os.name == "nt" else "observed_live_processes"
        assert resources.report()["final"][field] == 0


@pytest.mark.parametrize("fail", [False, True])
def test_cli_retains_opt_in_diagnostics_on_success_and_failure(tmp_path, monkeypatch, capsys, fail):
    from scripts import verify_cnn_api_scheduling as script

    directory = tmp_path / "evidence"
    monkeypatch.setattr(script.sys, "argv", ["probe", "--diagnostic-dir", str(directory)])

    def fake_verify(request, jobs, **kwargs):
        jobs.mkdir()
        (jobs / "evidence.txt").write_text("synthetic failure evidence", encoding="utf-8")
        if fail:
            raise RuntimeError("native exit")
        return {"status": "succeeded"}

    monkeypatch.setattr(script, "verify", fake_verify)
    assert script.main() == int(fail)
    assert (directory / "jobs/evidence.txt").exists()
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    assert report == json.loads(capsys.readouterr().out)
    assert report["retained_evidence"] is True


def test_cli_never_reuses_existing_diagnostic_directory(tmp_path, monkeypatch, capsys):
    from scripts import verify_cnn_api_scheduling as script

    marker = tmp_path / "report.json"
    marker.write_text("existing evidence", encoding="utf-8")
    monkeypatch.setattr(script.sys, "argv", ["probe", "--diagnostic-dir", str(tmp_path)])
    monkeypatch.setattr(script, "verify", lambda *a, **kw: pytest.fail("must not run"))
    assert script.main() == 1
    assert json.loads(capsys.readouterr().out)["error_type"] == "FileExistsError"
    assert marker.read_text(encoding="utf-8") == "existing evidence"


def test_diagnostic_write_failure_preserves_original_failure_on_stdout(tmp_path, monkeypatch, capsys):
    from scripts import verify_cnn_api_scheduling as script

    monkeypatch.setattr(script.sys, "argv", ["probe", "--diagnostic-dir", str(tmp_path / "evidence")])

    def fail(*args, **kwargs):
        raise RuntimeError("original worker error")

    def disk_full(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(script, "verify", fail)
    monkeypatch.setattr(script.Path, "write_text", disk_full)
    assert script.main() == 1
    report = json.loads(capsys.readouterr().out)
    assert report["error"] == "original worker error"
    assert report["diagnostic_report_saved"] is False
    assert "disk full" in report["diagnostic_write_error"]


@pytest.mark.parametrize("status", ["unsupported", "failed", "unavailable"])
def test_requested_resource_failure_cannot_be_reported_as_success(monkeypatch, capsys, status):
    from scripts import _windows_job_resources as native
    from scripts import verify_cnn_api_scheduling as script
    from scripts._linux_process_resources import OwnedLinuxResources

    monkeypatch.setattr(script.sys, "argv", ["probe", "--sample-resources"])
    monkeypatch.setattr(script, "verify", lambda *a, **kw: {"status": "succeeded"})
    monkeypatch.setattr(native.OwnedJobResources, "report", lambda self: {"status": status})
    monkeypatch.setattr(OwnedLinuxResources, "report", lambda self: {"status": status})
    assert script.main() == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed" and result["resources"]["status"] == status


def test_non_windows_resource_request_rejected_before_file_or_service_access(monkeypatch):
    from scripts import verify_cnn_api_scheduling as script
    from scripts._windows_job_resources import OwnedJobResources

    monkeypatch.setattr(script.os, "name", "posix")
    monkeypatch.setattr(script.sys, "platform", "darwin")
    monitor = OwnedJobResources()
    with pytest.raises(ValueError, match="only on Windows"):
        verify("missing.json", "unused", resources=monitor)
    assert monitor.report()["status"] == "unsupported"
