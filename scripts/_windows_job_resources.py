"""Read-only accounting for an already-owned smoke Job Object (Windows only).

Definitions: Microsoft JOBOBJECT_BASIC_ACCOUNTING_INFORMATION and
JOBOBJECT_EXTENDED_LIMIT_INFORMATION. No process enumeration or limits changed.
"""
from __future__ import annotations

import os
import time
from collections import deque
from datetime import datetime, timezone


def query_job(handle):
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                    ("flags", wintypes.DWORD), ("minimum", ctypes.c_size_t),
                    ("maximum", ctypes.c_size_t), ("active_limit", wintypes.DWORD),
                    ("affinity", ctypes.c_size_t), ("priority", wintypes.DWORD), ("scheduling", wintypes.DWORD)]

    class Extended(ctypes.Structure):
        _fields_ = [("basic", Basic), ("io", ctypes.c_ulonglong * 6),
                    ("process_limit", ctypes.c_size_t), ("job_limit", ctypes.c_size_t),
                    ("process_peak", ctypes.c_size_t), ("job_peak", ctypes.c_size_t)]

    class Accounting(ctypes.Structure):
        _fields_ = [("user", ctypes.c_longlong), ("kernel", ctypes.c_longlong),
                    ("period_user", ctypes.c_longlong), ("period_kernel", ctypes.c_longlong),
                    ("page_faults", wintypes.DWORD), ("total", wintypes.DWORD),
                    ("active", wintypes.DWORD), ("terminated_by_limit", wintypes.DWORD)]

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel.QueryInformationJobObject
    query.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
    query.restype = wintypes.BOOL
    accounting, memory = Accounting(), Extended()
    for category, value in ((1, accounting), (9, memory)):
        if not query(wintypes.HANDLE(handle), category, ctypes.byref(value), ctypes.sizeof(value), None):
            raise ctypes.WinError(ctypes.get_last_error())
    return {"cpu_user_seconds": accounting.user / 10000000,
            "cpu_kernel_seconds": accounting.kernel / 10000000,
            "total_processes": accounting.total, "active_processes": accounting.active,
            "job_peak_commit_bytes": memory.job_peak}


class OwnedJobResources:
    """Bounded poll-aligned history; query failures never hide training errors."""

    def __init__(self):
        self._handle = None
        self._started = time.monotonic()
        self._started_utc = datetime.now(timezone.utc).isoformat()
        self._samples = deque(maxlen=600)
        self._count = 0
        self._error = None
        self._status = "not_started"
        self._max_active = 0

    def bind(self, handle):
        if os.name != "nt":
            self._status = "unsupported"
            return
        if not handle:
            self._status = "unavailable"
            return
        self._handle = handle
        self._status = "sampling"
        self.sample("assigned")

    def sample(self, phase="poll"):
        if self._handle is None or self._error is not None:
            return
        try:
            value = query_job(self._handle)
            value.update(elapsed_seconds=time.monotonic() - self._started, phase=phase)
            self._samples.append(value)
            self._count += 1
            self._max_active = max(self._max_active, value["active_processes"])
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            self._status = "failed"

    def finish(self):
        self.sample("before_handle_close")
        self._handle = None
        if self._status == "sampling":
            self._status = "complete"

    def report(self):
        return {"status": self._status, "error": self._error, "sample_count": self._count,
                "started_at_utc": self._started_utc,
                "history_limit": 600, "samples": [dict(item) for item in self._samples],
                "max_sampled_active_processes": self._max_active,
                "final": dict(self._samples[-1]) if self._samples else None,
                "scope": "Owned Windows Job Object including nested children, not whole host. "
                         "Commit peak is kernel-maintained, not RSS or GPU memory. CPU times are cumulative, "
                         "not utilization percentages. Samples align with HTTP polling, are not evenly spaced "
                         "or atomic across accounting/memory queries. Active-process peaks may be missed. "
                         "Final sample precedes handle close; zero active processes does not prove GPU memory release."}
