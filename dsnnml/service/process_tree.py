"""Cross-platform supervision helpers for spawned process trees.

The caller owns the process lifecycle.  This module only establishes the
platform containment primitive and performs a best-effort tree termination
with a direct-process fallback and a JSON-safe audit result.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import typing as _typing
from typing import Any, Callable


def isolate_current_process_group() -> None:
    """Make the current POSIX child the leader of its own process group."""
    if os.name != "posix":
        return
    try:
        os.setsid()
    except OSError:
        # The parent records containment failure when group termination is
        # attempted and falls back to terminating the direct process.
        pass


def arm_parent_death_containment(expected_parent_pid: int) -> None:
    """Fail closed unless this child dies with an abruptly lost Worker parent."""
    if not isinstance(expected_parent_pid, int) or expected_parent_pid < 1:
        raise ValueError("expected_parent_pid must be a positive integer")
    if os.name == "nt":
        # The parent assigns the suspended-by-start-event child to a
        # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE Job Object before releasing it.
        return
    if os.name != "posix" or not sys.platform.startswith("linux"):
        raise RuntimeError(
            "parent-death containment is supported only on Windows and Linux"
        )
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        error_number = ctypes.get_errno()
        raise OSError(error_number, os.strerror(error_number))
    if os.getppid() != expected_parent_pid:
        os.kill(os.getpid(), signal.SIGKILL)


def terminate_process_tree(
    process: Any,
    *,
    reason: str,
    windows_job_handle: _typing.Union[int, None] = None,
    containment_error: str = "",
    terminate_windows_job: _typing.Union[Callable[[int], _typing.Tuple[bool, str]], None] = None,
    kill_process_group: _typing.Union[Callable[[int, int], None], None] = None,
) -> _typing.Dict[str, Any]:
    """Terminate a spawned process tree and return JSON-safe audit evidence."""
    attempted_backend = ""
    primary_error = containment_error
    tree_termination_succeeded = False

    if os.name == "nt" and windows_job_handle is not None:
        attempted_backend = "windows_job_object"
        terminator = terminate_windows_job or terminate_windows_job_object
        tree_termination_succeeded, job_error = terminator(windows_job_handle)
        process.join(timeout=2.0)
        tree_termination_succeeded = (
            tree_termination_succeeded and not process.is_alive()
        )
        if job_error:
            primary_error = "; ".join(
                part for part in (primary_error, job_error) if part
            )
    elif process.pid is not None and os.name == "nt":
        attempted_backend = "windows_taskkill"
        try:
            completed = subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=5.0,
            )
            process.join(timeout=2.0)
            tree_termination_succeeded = (
                completed.returncode == 0 and not process.is_alive()
            )
            if completed.returncode != 0:
                message = completed.stderr.decode(errors="replace").strip()
                taskkill_error = f"taskkill exited with {completed.returncode}"
                if message:
                    taskkill_error += f": {message}"
                primary_error = "; ".join(
                    part for part in (primary_error, taskkill_error) if part
                )
        except (OSError, subprocess.SubprocessError) as exc:
            primary_error = "; ".join(
                part
                for part in (
                    primary_error,
                    f"{type(exc).__name__}: {exc}",
                )
                if part
            )
    elif process.pid is not None and os.name == "posix":
        attempted_backend = "posix_process_group"
        kill_group = kill_process_group or os.killpg
        try:
            kill_group(process.pid, signal.SIGTERM)
            process.join(timeout=0.5)
            try:
                kill_group(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.join(timeout=2.0)
            tree_termination_succeeded = not process.is_alive()
        except OSError as exc:
            primary_error = "; ".join(
                part
                for part in (
                    primary_error,
                    f"{type(exc).__name__}: {exc}",
                )
                if part
            )

    backend = attempted_backend
    if not tree_termination_succeeded:
        backend = "direct_process"
        try:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2.0)
            if process.is_alive():
                process.kill()
                process.join(timeout=2.0)
        except (OSError, ValueError) as exc:
            fallback_error = f"{type(exc).__name__}: {exc}"
            primary_error = "; ".join(
                part for part in (primary_error, fallback_error) if part
            )

    return {
        "reason": reason,
        "requested_scope": "process_tree",
        "attempted_backend": attempted_backend,
        "backend": backend,
        "tree_termination_succeeded": tree_termination_succeeded,
        "process_terminated": not process.is_alive(),
        "exitcode": process.exitcode,
        "error": primary_error,
    }


def create_windows_job(process: Any) -> _typing.Tuple[_typing.Union[int, None], str]:
    """Assign a Windows child to a kill-on-close Job Object."""
    if os.name != "nt" or process.pid is None:
        return None, ""
    import ctypes
    from ctypes import wintypes

    class BasicLimitInformation(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class ExtendedLimitInformation(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", BasicLimitInformation),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.OpenProcess.restype = wintypes.HANDLE
    job_handle = kernel32.CreateJobObjectW(None, None)
    if not job_handle:
        return None, str(ctypes.WinError(ctypes.get_last_error()))

    info = ExtendedLimitInformation()
    info.BasicLimitInformation.LimitFlags = 0x00002000
    configured = kernel32.SetInformationJobObject(
        job_handle,
        9,
        ctypes.byref(info),
        ctypes.sizeof(info),
    )
    if not configured:
        error = str(ctypes.WinError(ctypes.get_last_error()))
        kernel32.CloseHandle(job_handle)
        return None, error

    process_handle = kernel32.OpenProcess(
        0x0001 | 0x0100,
        False,
        process.pid,
    )
    if not process_handle:
        error = str(ctypes.WinError(ctypes.get_last_error()))
        kernel32.CloseHandle(job_handle)
        return None, error
    try:
        assigned = kernel32.AssignProcessToJobObject(job_handle, process_handle)
        if not assigned:
            error = str(ctypes.WinError(ctypes.get_last_error()))
            kernel32.CloseHandle(job_handle)
            return None, error
    finally:
        kernel32.CloseHandle(process_handle)
    return int(job_handle), ""


def terminate_windows_job_object(job_handle: int) -> _typing.Tuple[bool, str]:
    """Terminate every process assigned to one Windows Job Object."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    terminated = kernel32.TerminateJobObject(wintypes.HANDLE(job_handle), 1)
    if terminated:
        return True, ""
    return False, str(ctypes.WinError(ctypes.get_last_error()))


def close_windows_job(job_handle: int) -> None:
    """Close a Windows Job Object handle owned by the caller."""
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle(wintypes.HANDLE(job_handle))


def observe_owned_windows_job_exit(process: Any, job_handle: _typing.Union[int, None], *, allow_success=False) -> _typing.Union[_typing.Dict[str, Any], None]:
    """Read an existing owned containment handle, never infer a tree from a PID.

    Called after joining the direct child and before closing its Job Object.
    None means no proof; no process is killed and no global PID search occurs.
    """
    if (os.name != "nt" or job_handle is None or process.is_alive()
            or type(process.exitcode) is not int or (process.exitcode == 0 and not allow_success)
            or type(process.pid) is not int or process.pid < 1):
        return None
    import ctypes
    from ctypes import wintypes

    class Accounting(ctypes.Structure):
        _fields_ = [(name, ctypes.c_longlong) for name in (
            "TotalUserTime", "TotalKernelTime", "ThisPeriodTotalUserTime", "ThisPeriodTotalKernelTime")]
        _fields_ += [(name, wintypes.DWORD) for name in (
            "TotalPageFaultCount", "TotalProcesses", "ActiveProcesses", "TotalTerminatedProcesses")]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.QueryInformationJobObject
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    query.restype = wintypes.BOOL
    info = Accounting()
    if not query(wintypes.HANDLE(job_handle), 1, ctypes.byref(info), ctypes.sizeof(info), None):
        return None
    if info.ActiveProcesses != 0 or info.TotalProcesses < 1:
        return None
    return dict(backend="windows_job_object", active_processes=0, total_processes=int(info.TotalProcesses),
                child_pid=process.pid, supervisor_pid=os.getpid(), exitcode=process.exitcode)
