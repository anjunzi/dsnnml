"""Lifecycle-aligned background observations, reusing the standalone GPU query."""

import threading
from datetime import datetime, timezone

from scripts.probe_gpu_memory import probe


class GPUMemorySession:
    """A single-use context: preflight query, bounded periodic history, final query.

    Reads whole-device statistics, never claims process attribution or release.
    Query failure does not interrupt training; the completed report fails closed.
    """

    def __init__(self):
        self._stop = threading.Event()
        self._thread = None
        self._observations = []
        self._error = None
        self._identities = None
        self._finished = False
        self._entered = False

    def _sample(self, phase):
        if self._error is not None:
            return
        # Reserve one entry for the explicit post-service query.
        if len(self._observations) >= (600 if phase == "after_service" else 599):
            self._error = "GPU observation limit reached; lifecycle coverage incomplete"
            return
        try:
            result = probe(samples=1)
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"
            return
        self._observations.append({"phase": phase, "result": result})
        if result["status"] != "complete":
            self._error = "GPU query incomplete; see retained observation"
            return
        identities = {item["uuid"] for item in result["devices"]}
        if self._identities is not None and identities != self._identities:
            self._error = "GPU device set changed during service lifecycle"
        self._identities = identities

    def _run(self):
        while not self._stop.wait(0.5):
            self._sample("during_service")
            if self._error is not None:
                return

    def __enter__(self):
        if self._entered:
            raise RuntimeError("GPU memory session cannot be reused")
        self._entered = True
        self._sample("before_service")
        if self._error:
            raise RuntimeError(self._error)
        self._thread = threading.Thread(target=self._run, name="dsnnml-gpu-memory", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=6)
        if self._thread.is_alive():
            self._error = "GPU sampler did not stop within the query timeout allowance"
            return False
        self._sample("after_service")
        self._finished = True
        return False

    def report(self):
        # Never inspect a list still being mutated by the sampler thread.
        if self._thread is not None and self._thread.is_alive():
            return {"status": "failed", "error": self._error or "sampler still running"}
        maximum = {}
        for observation in self._observations:
            for device in observation["result"]["devices"]:
                used = device["max_observed_used_mib"]
                if used is not None:
                    uuid = device["uuid"]
                    maximum[uuid] = max(maximum.get(uuid, used), used)
        return {
            "status": "complete" if self._finished and self._error is None else "failed",
            "error": self._error, "reported_at_utc": datetime.now(timezone.utc).isoformat(),
            "max_observed_used_mib_by_uuid": maximum,
            "observations": list(self._observations),
            "scope": "Whole GPU across all applications, sampled before/during/after owned service. "
                     "Not DSNNML attribution, strict peak, GPU kernel overlap or release proof. "
                     "Intervals include command time; short peaks can be missed.",
        }
