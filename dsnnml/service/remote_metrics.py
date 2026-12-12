"""Bounded in-process counters and Prometheus rendering for remote control."""

from __future__ import annotations

import math
import threading
import typing as _typing
from collections import Counter
from datetime import datetime, timezone

from dsnnml.service.remote_execution_repository import RemoteLedgerMetricsSnapshot

_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
_OPERATIONS = frozenset(
    {
        "enqueue",
        "claim",
        "status",
        "register",
        "attempt",
        "cancel",
        "outbox",
        "metrics",
        "other",
    }
)


class RemoteControlMetrics:
    """Thread-safe, cardinality-bounded request and ledger-operation metrics."""

    def __init__(
        self,
        *,
        server_certificate_not_after: str = "",
        client_ca_earliest_expiry: str = "",
        crl_next_update: str = "",
    ) -> None:
        self._lock = threading.Lock()
        self._requests: Counter[_typing.Tuple[str, str]] = Counter()
        self._errors: Counter[str] = Counter()
        self._ledger_count: Counter[str] = Counter()
        self._ledger_sum: Counter[str] = Counter()
        self._ledger_buckets: Counter[_typing.Tuple[str, float]] = Counter()
        self._replays: Counter[str] = Counter()
        self._certificate_expiries = {
            "server": server_certificate_not_after,
            "client_ca": client_ca_earliest_expiry,
            "crl": crl_next_update,
        }

    def record_request(self, operation: str, status_code: int) -> None:
        operation = _bounded_operation(operation)
        status = str(status_code) if 100 <= status_code <= 599 else "unknown"
        with self._lock:
            self._requests[(operation, status)] += 1

    def record_error(self, code: str) -> None:
        stable_code = code if _is_stable_error_code(code) else "REMOTE_UNKNOWN"
        with self._lock:
            self._errors[stable_code] += 1

    def observe_ledger(self, operation: str, seconds: float) -> None:
        operation = _bounded_operation(operation)
        seconds = max(0.0, float(seconds))
        with self._lock:
            self._ledger_count[operation] += 1
            self._ledger_sum[operation] += seconds
            for bucket in _LATENCY_BUCKETS:
                if seconds <= bucket:
                    self._ledger_buckets[(operation, bucket)] += 1

    def record_replay(self, operation: str) -> None:
        with self._lock:
            self._replays[_bounded_operation(operation)] += 1

    def render_prometheus(
        self,
        ledger: RemoteLedgerMetricsSnapshot,
        *,
        observed_at: _typing.Union[datetime, None] = None,
    ) -> str:
        now = observed_at or datetime.now(timezone.utc)
        if now.tzinfo is None:
            raise ValueError("remote metrics observed_at must be timezone-aware")
        with self._lock:
            requests = dict(self._requests)
            errors = dict(self._errors)
            ledger_count = dict(self._ledger_count)
            ledger_sum = dict(self._ledger_sum)
            ledger_buckets = dict(self._ledger_buckets)
            replays = dict(self._replays)
        lines = [
            "# HELP dsnnml_remote_workers Remote Worker registration and liveness.",
            "# TYPE dsnnml_remote_workers gauge",
            _metric("dsnnml_remote_workers", ledger.workers_registered, {"state": "registered"}),
            _metric("dsnnml_remote_workers", ledger.workers_online, {"state": "online"}),
            "# HELP dsnnml_remote_worker_slots Remote Worker slot capacity.",
            "# TYPE dsnnml_remote_worker_slots gauge",
            _metric("dsnnml_remote_worker_slots", ledger.worker_slots_capacity, {"state": "capacity"}),
            _metric("dsnnml_remote_worker_slots", ledger.worker_slots_available, {"state": "available"}),
            "# HELP dsnnml_remote_attempts Durable attempts by state.",
            "# TYPE dsnnml_remote_attempts gauge",
        ]
        for state in ("queued", "running", "canceling", "succeeded", "failed", "canceled", "timed_out"):
            lines.append(
                _metric("dsnnml_remote_attempts", ledger.attempts_by_state.get(state, 0), {"state": state})
            )
        lines.extend(
            [
                _help_gauge("dsnnml_remote_queued_claimed", "Queued attempts with an active claim.", ledger.queued_claimed),
                _help_gauge("dsnnml_remote_active_leases", "Running or canceling active leases.", ledger.active_leases),
                _help_gauge("dsnnml_remote_expired_leases", "Expired leases awaiting isolation.", ledger.expired_leases),
                _help_gauge("dsnnml_remote_pending_cancellations", "Cancellation commands awaiting acknowledgement.", ledger.pending_cancellations),
                _help_gauge("dsnnml_remote_pending_outbox", "Durable outbox events awaiting aggregation.", ledger.pending_outbox),
                _help_gauge("dsnnml_remote_oldest_queued_age_seconds", "Age of the oldest queued attempt.", ledger.oldest_queued_age_seconds),
                "# HELP dsnnml_remote_http_requests_total Internal HTTP responses.",
                "# TYPE dsnnml_remote_http_requests_total counter",
            ]
        )
        for (operation, status), value in sorted(requests.items()):
            lines.append(
                _metric("dsnnml_remote_http_requests_total", value, {"operation": operation, "status": status})
            )
        lines.extend(
            [
                "# HELP dsnnml_remote_errors_total Stable remote control errors.",
                "# TYPE dsnnml_remote_errors_total counter",
            ]
        )
        for code, value in sorted(errors.items()):
            lines.append(_metric("dsnnml_remote_errors_total", value, {"code": code}))
        lines.extend(
            [
                "# HELP dsnnml_remote_ledger_operation_seconds SQLite operation latency.",
                "# TYPE dsnnml_remote_ledger_operation_seconds histogram",
            ]
        )
        for operation in sorted(set(ledger_count) | {key[0] for key in ledger_buckets}):
            for bucket in _LATENCY_BUCKETS:
                lines.append(
                    _metric(
                        "dsnnml_remote_ledger_operation_seconds_bucket",
                        ledger_buckets.get((operation, bucket), 0),
                        {"operation": operation, "le": _number(bucket)},
                    )
                )
            lines.append(
                _metric(
                    "dsnnml_remote_ledger_operation_seconds_bucket",
                    ledger_count.get(operation, 0),
                    {"operation": operation, "le": "+Inf"},
                )
            )
            lines.append(
                _metric(
                    "dsnnml_remote_ledger_operation_seconds_sum",
                    ledger_sum.get(operation, 0.0),
                    {"operation": operation},
                )
            )
            lines.append(
                _metric(
                    "dsnnml_remote_ledger_operation_seconds_count",
                    ledger_count.get(operation, 0),
                    {"operation": operation},
                )
            )
        lines.extend(
            [
                "# HELP dsnnml_remote_replays_total Idempotent deliveries recognized as replays.",
                "# TYPE dsnnml_remote_replays_total counter",
            ]
        )
        for operation, value in sorted(replays.items()):
            lines.append(_metric("dsnnml_remote_replays_total", value, {"operation": operation}))
        lines.extend(self._certificate_metrics(now.astimezone(timezone.utc)))
        return "\n".join(lines) + "\n"

    def _certificate_metrics(self, now: datetime) -> _typing.List[str]:
        lines = [
            "# HELP dsnnml_remote_certificate_expiry_seconds Seconds until certificate or CRL expiry.",
            "# TYPE dsnnml_remote_certificate_expiry_seconds gauge",
        ]
        for kind, value in self._certificate_expiries.items():
            if value:
                expires = datetime.fromisoformat(value.replace("Z", "+00:00"))
                seconds = max(0.0, (expires - now).total_seconds())
                lines.append(_metric("dsnnml_remote_certificate_expiry_seconds", seconds, {"kind": kind}))
        return lines


def remote_operation(method: str, path: str) -> str:
    """Map arbitrary request paths to a fixed low-cardinality operation label."""
    if path.endswith("/claims:poll"):
        return "claim"
    if "/status" in path:
        return "status"
    if "/workers/" in path and method.upper() == "PUT":
        return "register"
    if "/attempts/" in path:
        return "attempt"
    if "cancel" in path:
        return "cancel"
    if path.endswith("/metrics"):
        return "metrics"
    return "other"


def _bounded_operation(value: str) -> str:
    return value if value in _OPERATIONS else "other"


def _is_stable_error_code(value: str) -> bool:
    return (
        isinstance(value, str)
        and value.startswith("REMOTE_")
        and len(value) <= 128
        and all(character.isupper() or character.isdigit() or character == "_" for character in value)
    )


def _metric(name: str, value: _typing.Union[int, float], labels: _typing.Union[_typing.Dict[str, str], None] = None) -> str:
    suffix = ""
    if labels:
        suffix = "{" + ",".join(
            f'{key}="{_escape_label(item)}"' for key, item in sorted(labels.items())
        ) + "}"
    return f"{name}{suffix} {_number(value)}"


def _help_gauge(name: str, help_text: str, value: _typing.Union[int, float]) -> str:
    return f"# HELP {name} {help_text}\n# TYPE {name} gauge\n{_metric(name, value)}"


def _number(value: _typing.Union[int, float]) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        return "0"
    return str(int(numeric)) if numeric.is_integer() else format(numeric, ".9g")


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')
