"""SQLite control-plane repository for production orders and training runs.

SQLite is the local single-instance persistence baseline.  Existing
``_orders/*.json`` and ``*/status.json`` records are imported idempotently so
upgrading does not require an offline migration command.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SCHEMA_VERSION = 1


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _json_dump(payload: dict[str, Any]) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


class OrderConflictError(ValueError):
    """An immutable order id or idempotency key was reused inconsistently."""


class ProductionOrderRepository:
    """Persist orders and training runs in a local SQLite control plane."""

    def __init__(self, jobs_dir: str | Path):
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_dir / "control_plane.sqlite3"
        self._initialize_schema()
        self._import_legacy_files()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS production_orders (
                    order_id TEXT PRIMARY KEY,
                    order_json TEXT NOT NULL,
                    reserved_job_id TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE UNIQUE INDEX IF NOT EXISTS ux_orders_idempotency_key
                    ON production_orders(idempotency_key)
                    WHERE idempotency_key <> '';

                CREATE TABLE IF NOT EXISTS training_runs (
                    job_id TEXT PRIMARY KEY,
                    order_id TEXT NOT NULL DEFAULT '',
                    status_json TEXT NOT NULL,
                    submitted_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ix_runs_order_id
                    ON training_runs(order_id);
                """
            )
            connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")

    @staticmethod
    def request_fingerprint(
        order: dict[str, Any],
        *,
        config_path: str | None,
        shared_defaults_path: str | None,
        device: str,
        overrides: dict[str, Any],
    ) -> str:
        immutable_order = dict(order)
        immutable_order.pop("order_id", None)
        return _fingerprint(
            {
                "order": immutable_order,
                "execution": {
                    "config_path": config_path or "",
                    "shared_defaults_path": shared_defaults_path,
                    "device": device,
                    "overrides": overrides,
                },
            }
        )

    @staticmethod
    def _valid_id(value: str) -> bool:
        return _SAFE_ID.fullmatch(value) is not None

    def _import_legacy_files(self) -> None:
        """Import old JSON indexes and run snapshots without overwriting DB data."""
        legacy_orders = self.jobs_dir / "_orders"
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if legacy_orders.exists():
                for path in legacy_orders.glob("*.json"):
                    try:
                        record = json.loads(path.read_text(encoding="utf-8"))
                        order = record["order"]
                        order_id = str(order["order_id"])
                        job_ids = list(record.get("job_ids", []))
                        reserved_job_id = str(
                            record.get("latest_job_id")
                            or (job_ids[-1] if job_ids else "")
                        )
                        if not self._valid_id(order_id) or not reserved_job_id:
                            continue
                        connection.execute(
                            """
                            INSERT OR IGNORE INTO production_orders (
                                order_id, order_json, reserved_job_id,
                                request_fingerprint, idempotency_key,
                                created_at, updated_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                            """,
                            (
                                order_id,
                                _json_dump(order),
                                reserved_job_id,
                                str(
                                    record.get("request_fingerprint")
                                    or _fingerprint({"legacy_order": order})
                                ),
                                str(record.get("idempotency_key") or ""),
                                str(record.get("created_at") or _utc_now()),
                                str(record.get("updated_at") or _utc_now()),
                            ),
                        )
                    except (
                        OSError,
                        json.JSONDecodeError,
                        KeyError,
                        TypeError,
                        sqlite3.IntegrityError,
                    ):
                        continue

            for status_path in self.jobs_dir.glob("*/status.json"):
                try:
                    info = json.loads(status_path.read_text(encoding="utf-8"))
                    existing = connection.execute(
                        "SELECT 1 FROM training_runs WHERE job_id = ?",
                        (str(info["job_id"]),),
                    ).fetchone()
                    if existing is None:
                        self._upsert_run(connection, info)
                    self._import_order_snapshot(connection, info)
                except (
                    OSError,
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ):
                    continue

    def _import_order_snapshot(
        self,
        connection: sqlite3.Connection,
        info: dict[str, Any],
    ) -> None:
        order_id = str(info.get("order_id") or "")
        job_id = str(info["job_id"])
        if not order_id or not self._valid_id(order_id):
            return
        order_path = self.jobs_dir / job_id / "order.json"
        if not order_path.exists():
            return
        order = json.loads(order_path.read_text(encoding="utf-8"))
        now = str(info.get("submitted_at") or _utc_now())
        connection.execute(
            """
            INSERT OR IGNORE INTO production_orders (
                order_id, order_json, reserved_job_id, request_fingerprint,
                idempotency_key, created_at, updated_at
            ) VALUES (?, ?, ?, ?, '', ?, ?)
            """,
            (
                order_id,
                _json_dump(order),
                job_id,
                _fingerprint({"legacy_order": order}),
                now,
                now,
            ),
        )

    def reserve(
        self,
        *,
        order: dict[str, Any],
        job_id: str,
        request_fingerprint: str,
        idempotency_key: str | None,
        initial_run: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], bool]:
        """Reserve an order and optionally its pending run in one transaction."""
        order_id = str(order["order_id"])
        if not self._valid_id(order_id):
            raise ValueError("invalid order_id")
        if initial_run is not None and (
            initial_run.get("job_id") != job_id
            or initial_run.get("order_id") != order_id
            or initial_run.get("status") != "pending"
        ):
            raise ValueError("initial_run must be pending and match job_id/order_id")
        key = idempotency_key or ""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if key:
                row = connection.execute(
                    "SELECT * FROM production_orders WHERE idempotency_key = ?",
                    (key,),
                ).fetchone()
                if row is not None:
                    if row["request_fingerprint"] != request_fingerprint:
                        raise OrderConflictError(
                            "idempotency_key was already used for a different request"
                        )
                    return self._order_record(connection, row), True

            row = connection.execute(
                "SELECT * FROM production_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            if row is not None:
                if row["request_fingerprint"] != request_fingerprint:
                    raise OrderConflictError(
                        f"production order is immutable and already exists: {order_id}"
                    )
                return self._order_record(connection, row), True

            now = _utc_now()
            try:
                connection.execute(
                    """
                    INSERT INTO production_orders (
                        order_id, order_json, reserved_job_id,
                        request_fingerprint, idempotency_key,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        order_id,
                        _json_dump(order),
                        job_id,
                        request_fingerprint,
                        key,
                        now,
                        now,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise OrderConflictError(
                    "order or idempotency key was reserved concurrently"
                ) from exc
            if initial_run is not None:
                existing_run = connection.execute(
                    "SELECT 1 FROM training_runs WHERE job_id = ?", (job_id,)
                ).fetchone()
                if existing_run is not None:
                    raise OrderConflictError(f"job_id already exists: {job_id}")
                self._upsert_run(connection, initial_run)
            row = connection.execute(
                "SELECT * FROM production_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            assert row is not None
            return self._order_record(connection, row), False

    def _order_record(
        self,
        connection: sqlite3.Connection,
        row: sqlite3.Row,
    ) -> dict[str, Any]:
        run_rows = connection.execute(
            """
            SELECT job_id FROM training_runs
            WHERE order_id = ?
            ORDER BY julianday(submitted_at), rowid
            """,
            (row["order_id"],),
        ).fetchall()
        job_ids = [str(run["job_id"]) for run in run_rows]
        reserved_job_id = str(row["reserved_job_id"])
        if reserved_job_id and reserved_job_id not in job_ids:
            job_ids.append(reserved_job_id)
        return {
            "schema_version": "1.0",
            "order": json.loads(row["order_json"]),
            "job_ids": job_ids,
            "latest_job_id": job_ids[-1] if job_ids else reserved_job_id,
            "request_fingerprint": row["request_fingerprint"],
            "idempotency_key": row["idempotency_key"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }

    def get(self, order_id: str) -> dict[str, Any] | None:
        if not self._valid_id(order_id):
            return None
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM production_orders WHERE order_id = ?",
                (order_id,),
            ).fetchone()
            return self._order_record(connection, row) if row is not None else None

    def list(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM production_orders ORDER BY created_at DESC, order_id"
            ).fetchall()
            return [self._order_record(connection, row) for row in rows]

    def _upsert_run(
        self,
        connection: sqlite3.Connection,
        info: dict[str, Any],
    ) -> None:
        job_id = str(info["job_id"])
        if not self._valid_id(job_id):
            raise ValueError("invalid job_id")
        now = _utc_now()
        connection.execute(
            """
            INSERT INTO training_runs (
                job_id, order_id, status_json, submitted_at, updated_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                order_id = excluded.order_id,
                status_json = excluded.status_json,
                submitted_at = excluded.submitted_at,
                updated_at = excluded.updated_at
            """,
            (
                job_id,
                str(info.get("order_id") or ""),
                _json_dump(info),
                str(info.get("submitted_at") or now),
                now,
            ),
        )

    def upsert_run(self, info: dict[str, Any]) -> None:
        with self._connect() as connection:
            self._upsert_run(connection, info)

    def get_run(self, job_id: str) -> dict[str, Any] | None:
        if not self._valid_id(job_id):
            return None
        with self._connect() as connection:
            row = connection.execute(
                "SELECT status_json FROM training_runs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            return json.loads(row["status_json"]) if row is not None else None

    def list_runs(self) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT status_json FROM training_runs
                ORDER BY julianday(submitted_at), job_id
                """
            ).fetchall()
            return [json.loads(row["status_json"]) for row in rows]
