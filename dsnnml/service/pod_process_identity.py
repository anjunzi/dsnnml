"""Read-only, single-process observations for future POD recovery ownership.

The caller must retain the capture digest in trusted server state. A client
supplied identity/digest pair is NOT authority. This module never kills a PID,
infers tree exit, reconciles a Run, or grants retry permission by itself.
Scope identifiers assume the same trusted OS installation; they are not
remote host attestation and do not support cloned systems or restored clocks.
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

CONTRACT = "pod-process-identity-v1"


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def _local_scope():
    if sys.platform.startswith("linux"):
        boot = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
        if not re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", boot):
            raise ValueError("invalid Linux boot identity")
        return {"platform": "linux", "boot_id": boot,
                "pid_namespace": os.stat("/proc/self/ns/pid").st_ino,
                "mount_namespace": os.stat("/proc/self/ns/mnt").st_ino}
    if os.name == "nt":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                            winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
            machine, kind = winreg.QueryValueEx(key, "MachineGuid")
        if kind != winreg.REG_SZ or not isinstance(machine, str) or not machine.strip():
            raise ValueError("Windows machine identity unavailable")
        # Never expose the raw machine identifier in reports.
        return {"platform": "windows", "machine_sha256": hashlib.sha256(machine.lower().encode()).hexdigest()}
    raise ValueError("POD process identity supports only Windows and Linux")


def _linux_process(pid):
    try:
        with (Path("/proc") / str(pid) / "stat").open("rb") as stream:
            raw = stream.read(16385)
    except FileNotFoundError:
        return None
    if len(raw) > 16384:
        raise ValueError("process stat exceeds bounds")
    text = raw.decode("utf-8", errors="strict")
    prefix, suffix = text.rsplit(") ", 1)
    if int(prefix.split("(", 1)[0].strip()) != pid:
        raise ValueError("process stat PID differs")
    fields = suffix.split()
    state, birth = fields[0], int(fields[19])
    if state not in {"R", "S", "D", "Z", "T", "t", "W", "X", "x", "K", "P", "I"} or birth <= 0:
        raise ValueError("invalid Linux process observation")
    return {"created": birth, "stopped": state in {"Z", "X", "x"}}


def _windows_process(pid):
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    kernel.GetProcessTimes.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    handle = kernel.OpenProcess(0x00100000 | 0x1000, False, pid)  # synchronize + limited query, no termination rights
    if not handle:
        error = ctypes.get_last_error()
        if error == 87:  # nonexistent PID; access denied is deliberately NOT exit evidence
            return None
        raise OSError(error, "cannot observe owned process")
    try:
        created, exited, kernel_time, user_time = (wintypes.FILETIME() for _ in range(4))
        if not kernel.GetProcessTimes(handle, ctypes.byref(created), ctypes.byref(exited),
                                      ctypes.byref(kernel_time), ctypes.byref(user_time)):
            raise OSError(ctypes.get_last_error(), "process creation time unavailable")
        state = kernel.WaitForSingleObject(handle, 0)
        if state not in (0, 258):
            raise OSError("process wait state unavailable")
        birth = (int(created.dwHighDateTime) << 32) | int(created.dwLowDateTime)
        if birth <= 0:
            raise ValueError("invalid Windows process creation identity")
        return {"created": birth, "stopped": state == 0}
    finally:
        kernel.CloseHandle(handle)


def _process(pid):
    return _windows_process(pid) if os.name == "nt" else _linux_process(pid)


def _pid(value):
    if type(value) is not int or not 0 < value <= 0xFFFFFFFF:
        raise ValueError("PID must be a positive 32-bit integer")


def capture_pod_process(pid):
    """Capture a live process; caller stores identity and digest separately.

    Failure means ownership was not established; do not release a launch gate.
    The caller must already own the process being captured (not a client PID).
    """
    _pid(pid)
    scope = _local_scope()
    process = _process(pid)
    if process is None or process["stopped"] or _local_scope() != scope:
        raise ValueError("live process identity could not be captured")
    identity = {"contract": CONTRACT, "scope": scope, "pid": pid, "created": process["created"]}
    return {"identity": identity, "sha256": _digest(identity)}


def observe_pod_process(identity, *, expected_sha256):
    """Observe captured identity against a digest from trusted server storage.

    running/unknown both forbid interpreting this as exit. stopped refers only
    to this original process, never its children or a whole Run. No caching.
    """
    result = {"scope": "single_process_only", "status": "unknown", "reason": "identity_invalid"}
    try:
        if (type(identity) is not dict or set(identity) != {"contract", "scope", "pid", "created"}
                or identity["contract"] != CONTRACT or type(identity["scope"]) is not dict
                or type(identity["created"]) is not int or not 0 < identity["created"] <= 0xFFFFFFFFFFFFFFFF
                or type(expected_sha256) is not str or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)):
            return result
        _pid(identity["pid"])
        if _digest(identity) != expected_sha256:
            return {**result, "reason": "identity_digest_mismatch"}
        scope = _local_scope()
        if identity["scope"] != scope:
            return {**result, "reason": "local_scope_changed"}
        current = _process(identity["pid"])
        if _local_scope() != scope:
            return {**result, "reason": "local_scope_changed"}
        if current is None:
            return {**result, "status": "stopped", "reason": "original_pid_absent"}
        if current["created"] != identity["created"]:
            return {**result, "status": "stopped", "reason": "pid_reused"}
        if current["stopped"]:
            return {**result, "status": "stopped", "reason": "original_process_terminated"}
        return {**result, "status": "running", "reason": "original_process_present"}
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        return {**result, "reason": "observation_unavailable"}
