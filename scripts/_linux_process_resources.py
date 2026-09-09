"""Best-effort Linux /proc accounting for observed descendants of an owned PID.

No host-wide process scan. Identity is (PID,starttime). Not cgroup accounting:
unobserved short-lived/orphaned children and their final CPU time may be missed.
"""
from __future__ import annotations

import os
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path


def parse_stat(text):
    # comm may contain spaces and ')'; the final ')' precedes fixed stat fields.
    prefix, separator, suffix = text.rpartition(")")
    fields = suffix.split()
    if not separator or "(" not in prefix or len(fields) < 22:
        raise ValueError("invalid proc stat")
    result = {"pid": int(prefix.split("(", 1)[0]), "state": fields[0],
              "ppid": int(fields[1]), "user_ticks": int(fields[11]),
              "kernel_ticks": int(fields[12]), "start": int(fields[19]), "rss_pages": int(fields[21])}
    if result["pid"] <= 0 or any(result[key] < 0 for key in ("ppid", "user_ticks", "kernel_ticks", "start", "rss_pages")):
        raise ValueError("invalid proc counters")
    return result


class OwnedLinuxResources:
    def __init__(self, proc_root="/proc", *, clock_ticks=None, page_size=None):
        self._proc = Path(proc_root)
        self._ticks = clock_ticks if clock_ticks is not None else os.sysconf("SC_CLK_TCK")
        self._page = page_size if page_size is not None else os.sysconf("SC_PAGE_SIZE")
        if self._ticks <= 0 or self._page <= 0:
            raise ValueError("invalid Linux clock/page size")
        self._known = {}  # lifetime cap; each identity retains its last observed CPU counters
        self._samples = deque(maxlen=600)
        self._count = 0
        self._peak_rss = 0
        self._status, self._error = "not_started", None
        self._started = time.monotonic()
        self._utc = datetime.now(timezone.utc).isoformat()

    def _stat(self, pid):
        try:
            result = parse_stat((self._proc / str(pid) / "stat").read_text(encoding="utf-8", errors="replace"))
        except FileNotFoundError:
            return None
        if result["pid"] != pid:
            raise ValueError("proc PID mismatch")
        return result

    def bind(self, pid):
        try:
            if type(pid) is not int or pid < 1:
                raise ValueError("owned service PID required")
            root = self._stat(pid)
            if root is None:
                raise RuntimeError("owned service vanished before sampling")
            self._known[(pid, root["start"])] = root
            self._status = "sampling"
            self.sample("bound")
        except Exception as exc:
            self._fail(exc)

    def _fail(self, exc):
        self._status, self._error = "failed", f"{type(exc).__name__}: {exc}"

    def sample(self, phase="poll"):
        if self._status != "sampling":
            return
        try:
            pending, seen, present = list(self._known), set(), []
            while pending:
                identity = pending.pop()
                if identity in seen:
                    continue
                seen.add(identity)
                pid, birth = identity
                current = self._stat(pid)
                if current is None or current["start"] != birth:
                    continue  # Never read descendants of a reused PID.
                children = set()
                try:
                    tasks = list((self._proc / str(pid) / "task").iterdir())
                except FileNotFoundError:
                    tasks = None
                for task in tasks or []:
                    if not task.name.isdigit():
                        continue
                    try:
                        children.update(int(value) for value in (task / "children").read_text().split())
                    except FileNotFoundError:
                        # A missing task is an exit race; a live task without children support is not.
                        if task.exists():
                            raise RuntimeError("proc task children unavailable")
                verified = self._stat(pid)
                if verified is None or verified["start"] != birth:
                    continue
                if tasks is None:
                    raise RuntimeError("live proc task directory unavailable")
                self._known[identity] = verified
                present.append(verified)
                for child_pid in children:
                    child = self._stat(child_pid)
                    if child is None or child["ppid"] != pid or child["start"] < birth:
                        continue
                    parent_now = self._stat(pid)
                    if parent_now is None or parent_now["start"] != birth:
                        continue
                    key = (child_pid, child["start"])
                    if key not in self._known:
                        if len(self._known) >= 10000:
                            raise RuntimeError("observed process identity budget exceeded")
                        self._known[key] = child
                    pending.append(key)
            rss = sum(item["rss_pages"] * self._page for item in present)
            self._peak_rss = max(self._peak_rss, rss)
            self._samples.append({"phase": phase, "elapsed_seconds": time.monotonic() - self._started,
                                  "observed_present_processes": len(present),
                                  "observed_live_processes": sum(item["state"] != "Z" for item in present),
                                  "sampled_rss_sum_bytes": rss,
                                  "observed_cpu_user_seconds": sum(item["user_ticks"] for item in self._known.values()) / self._ticks,
                                  "observed_cpu_kernel_seconds": sum(item["kernel_ticks"] for item in self._known.values()) / self._ticks})
            self._count += 1
        except Exception as exc:
            self._fail(exc)

    def finish(self):
        self.sample("after_service_shutdown")
        if self._status == "sampling":
            self._status = "complete"

    def report(self):
        return {"status": self._status, "error": self._error, "started_at_utc": self._utc,
                "sample_count": self._count, "history_limit": 600, "observed_identities": len(self._known),
                "max_sampled_rss_sum_bytes": self._peak_rss,
                "samples": [dict(item) for item in self._samples],
                "final": dict(self._samples[-1]) if self._samples else None,
                "scope": "Linux observed descendants only, identified by PID/starttime; not a cgroup or host total. "
                         "Short-lived/unseen orphans can be missed. CPU is the sum of last observed counters, "
                         "not full lifetime accounting. RSS sum can double-count shared pages and is approximate. "
                         "Queries are non-atomic; sampled maximum is not a strict peak. Zero observed live "
                         "processes does not prove full-tree or GPU cleanup. No GPU memory measurement."}
