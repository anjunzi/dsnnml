"""Terminate only the test-owned supervisor; verify its owned candidate exits."""

import multiprocessing
import os
import time
from pathlib import Path

import pytest

from dsnnml.training.parallel_hpo import evaluate_parallel_candidates


def _live_candidate(params):
    Path(params["marker"]).write_text(str(os.getpid()))
    time.sleep(20)
    return 1


def _supervisor(marker):
    evaluate_parallel_candidates(_live_candidate, [{"marker": marker}],
        directions=["minimize"], max_workers=1, timeout_seconds=25)


@pytest.mark.skipif(os.name != "nt", reason="actual Windows Job Object acceptance")
def test_abrupt_owned_parent_exit_kills_candidate(tmp_path):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    marker = tmp_path / "candidate-pid"
    supervisor = multiprocessing.get_context("spawn").Process(target=_supervisor, args=(str(marker),))
    handle = None
    try:
        supervisor.start()
        deadline = time.monotonic() + 15
        while not marker.exists() and supervisor.is_alive() and time.monotonic() < deadline:
            time.sleep(.02)
        assert marker.exists(), "owned candidate did not start"
        pid = int(marker.read_text())
        assert pid not in (os.getpid(), supervisor.pid)
        handle = kernel.OpenProcess(0x00100000 | 0x0001, False, pid)
        assert handle, "could not observe test-owned candidate"
        assert kernel.WaitForSingleObject(handle, 0) == 258
        supervisor.terminate()
        supervisor.join(5)
        assert not supervisor.is_alive()
        assert kernel.WaitForSingleObject(handle, 5000) == 0, "candidate survived its parent"
    finally:
        if supervisor.pid is not None:
            if supervisor.is_alive():
                supervisor.terminate()
            supervisor.join(5)
        if handle:
            if kernel.WaitForSingleObject(handle, 0) == 258:
                kernel.TerminateProcess(handle, 1)
                kernel.WaitForSingleObject(handle, 5000)
            kernel.CloseHandle(handle)
        supervisor.close()
