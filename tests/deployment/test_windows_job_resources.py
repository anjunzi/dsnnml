from __future__ import annotations

import sys

import pytest

from scripts import _windows_job_resources as resources


def test_sample_history_is_bounded_and_finish_detaches_handle(monkeypatch):
    monkeypatch.setattr(resources.os, "name", "nt")
    calls = []

    def query(handle):
        calls.append(handle)
        return {"active_processes": 2, "job_peak_commit_bytes": 123,
                "cpu_user_seconds": 1, "cpu_kernel_seconds": 2, "total_processes": 5}

    monkeypatch.setattr(resources, "query_job", query)
    monitor = resources.OwnedJobResources()
    monitor.bind(42)
    for _ in range(700):
        monitor.sample()
    monitor.finish()
    monitor.sample()
    report = monitor.report()
    assert report["status"] == "complete"
    assert report["sample_count"] == len(calls) == 702
    assert len(report["samples"]) == 600
    assert report["max_sampled_active_processes"] == 2
    assert report["final"]["phase"] == "before_handle_close"
    report["samples"][0]["active_processes"] = 999
    assert monitor.report()["samples"][0]["active_processes"] == 2


def test_query_failure_is_explicit_and_stops_queries(monkeypatch):
    monkeypatch.setattr(resources.os, "name", "nt")
    calls = []

    def fail(handle):
        calls.append(handle)
        raise OSError("query denied")

    monkeypatch.setattr(resources, "query_job", fail)
    monitor = resources.OwnedJobResources()
    monitor.bind(42)
    monitor.sample()
    monitor.finish()
    assert calls == [42]
    assert monitor.report()["status"] == "failed"
    assert monitor.report()["final"] is None
    assert "query denied" in monitor.report()["error"]


@pytest.mark.parametrize("platform, handle, status", [("posix", None, "unsupported"), ("nt", None, "unavailable")])
def test_missing_support_is_not_reported_as_zero_usage(monkeypatch, platform, handle, status):
    monkeypatch.setattr(resources.os, "name", platform)
    monitor = resources.OwnedJobResources()
    monitor.bind(handle)
    monitor.finish()
    assert monitor.report()["status"] == status
    assert monitor.report()["final"] is None


@pytest.mark.skipif(sys.platform != "win32", reason="requires real Windows Job Object")
def test_real_empty_owned_job_can_be_queried_and_detached():
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateJobObjectW
    create.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes = [wintypes.HANDLE]
    close.restype = wintypes.BOOL
    handle = create(None, None)
    assert handle, ctypes.get_last_error()
    try:
        monitor = resources.OwnedJobResources()
        monitor.bind(handle)
        monitor.finish()
        report = monitor.report()
        assert report["status"] == "complete", report
        assert report["sample_count"] == 2
        assert report["final"]["active_processes"] == 0
        assert report["final"]["total_processes"] == 0
        assert report["final"]["cpu_user_seconds"] == 0
        assert report["final"]["cpu_kernel_seconds"] == 0
        assert report["final"]["job_peak_commit_bytes"] == 0
    finally:
        assert close(handle), ctypes.get_last_error()
    monitor.sample()
    assert monitor.report() == report
