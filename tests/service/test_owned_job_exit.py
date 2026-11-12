"""Injected Windows accounting queries; no processes are launched or killed."""

import os
from types import SimpleNamespace

import pytest

from dsnnml.service.process_tree import observe_owned_windows_job_exit


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object accounting")
@pytest.mark.parametrize("active,total,success,expected", [(0, 2, True, True), (1, 2, True, False),
    (0, 0, True, False), (0, 2, False, False)])
def test_job_query_never_equates_direct_exit_with_tree_exit(monkeypatch, active, total, success, expected):
    import ctypes

    calls = []
    def query(handle, info_class, pointer, size, returned):
        calls.append(info_class)
        pointer._obj.ActiveProcesses = active
        pointer._obj.TotalProcesses = total
        return success
    monkeypatch.setattr(ctypes, "WinDLL", lambda *a, **k: SimpleNamespace(QueryInformationJobObject=query))
    process = SimpleNamespace(is_alive=lambda: False, exitcode=23, pid=123)
    result = observe_owned_windows_job_exit(process, 1234)
    assert calls == [1]
    if expected:
        assert result["active_processes"] == 0 and result["total_processes"] == 2
        assert result["child_pid"] == 123 and result["supervisor_pid"] == os.getpid()
    else:
        assert result is None


@pytest.mark.parametrize("alive,exitcode,handle", [(True, 23, 1), (False, None, 1), (False, 0, 1), (False, 23, None)])
def test_no_tree_proof_without_owned_exited_process(alive, exitcode, handle):
    process = SimpleNamespace(is_alive=lambda: alive, exitcode=exitcode, pid=123)
    assert observe_owned_windows_job_exit(process, handle) is None
