"""Transactional algorithm analysis state, separate from production orders."""

import json
import re
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from dsnnml.service.sensitivity_owner_lock import require_analysis_access
from dsnnml.service.sensitivity_source import _digest


class SensitivityTaskConflict(ValueError):
    pass


class SensitivityTaskRepository:
    def __init__(self, path, *, access_guard=None):
        self.path = Path(path).absolute()
        self._access_guard = access_guard
        if self.path.resolve() != self.path:
            raise ValueError("analysis state path must not redirect")
        require_analysis_access(self.path, self._access_guard)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.execute("CREATE TABLE IF NOT EXISTS sensitivity_tasks ("
                "task_id TEXT PRIMARY KEY, key_hash TEXT UNIQUE NOT NULL, request_hash TEXT NOT NULL, "
                "request_json TEXT NOT NULL, status TEXT NOT NULL, owner TEXT, report_id TEXT, "
                "error_code TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL)")

    @contextmanager
    def _connection(self):
        if self.path.resolve() != self.path:
            raise ValueError("analysis state path changed")
        require_analysis_access(self.path, self._access_guard)
        db = sqlite3.connect(str(self.path), timeout=5)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            require_analysis_access(self.path, self._access_guard)
            yield db
            require_analysis_access(self.path, self._access_guard)
            db.commit()
            # A refusal after commit does not undo the committed state. Never
            # acknowledge success or dispatch work after this check fails.
            require_analysis_access(self.path, self._access_guard)
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _record(row):
        if row is None:
            return None
        value = dict(row)
        value["request"] = json.loads(value.pop("request_json"))
        value.pop("key_hash")
        return value

    def submit(self, request, idempotency_key):
        if not isinstance(request, dict):
            raise ValueError("analysis task request must be an object")
        if (not isinstance(idempotency_key, str) or not idempotency_key.strip()
                or len(idempotency_key) > 128):
            raise ValueError("idempotency_key must contain 1..128 characters")
        raw = json.dumps(request, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        if len(raw.encode("utf-8")) > 65536:
            raise ValueError("analysis task request too large")
        fingerprint, key = _digest(request), _digest(idempotency_key)
        with self._connection() as db:
            row = db.execute("SELECT * FROM sensitivity_tasks WHERE key_hash=?", (key,)).fetchone()
            if row is not None:
                if row["request_hash"] != fingerprint:
                    raise SensitivityTaskConflict("idempotency key already binds a different request")
                return self._record(row), True
            task_id, now = uuid.uuid4().hex, time.time()
            db.execute("INSERT INTO sensitivity_tasks VALUES (?, ?, ?, ?, 'pending', NULL, NULL, NULL, ?, ?)",
                       (task_id, key, fingerprint, raw, now, now))
            return self._record(db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone()), False

    def get(self, task_id):
        with self._connection() as db:
            return self._record(db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone())

    def replay(self, request, idempotency_key):
        if not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128:
            raise ValueError("invalid idempotency key")
        with self._connection() as db:
            row = db.execute("SELECT * FROM sensitivity_tasks WHERE key_hash=?", (_digest(idempotency_key),)).fetchone()
            if row is not None and row["request_hash"] != _digest(request):
                raise SensitivityTaskConflict("idempotency key already binds a different request")
            return self._record(row)

    def interrupt_abandoned(self):
        """Caller must hold exclusive OS dispatcher ownership; never automatic on read."""
        with self._connection() as db:
            db.execute("UPDATE sensitivity_tasks SET status=CASE WHEN status='canceling' THEN 'canceled' ELSE 'failed' END, "
                "error_code=CASE WHEN status='canceling' THEN NULL ELSE 'ANALYSIS_INTERRUPTED' END, "
                "report_id=NULL, updated_at=? WHERE status IN ('pending','running','canceling')", (time.time(),))

    def claim(self, task_id, owner):
        if not isinstance(owner, str) or not owner or len(owner) > 128:
            raise ValueError("analysis worker owner is required")
        with self._connection() as db:
            cursor = db.execute("UPDATE sensitivity_tasks SET status='running', owner=?, updated_at=? "
                "WHERE task_id=? AND status='pending'", (owner, time.time(), task_id))
            return cursor.rowcount == 1

    def cancel(self, task_id):
        with self._connection() as db:
            row = db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None:
                raise KeyError(task_id)
            if row["status"] not in ("pending", "running", "canceling", "canceled"):
                raise SensitivityTaskConflict("terminal analysis task cannot be canceled")
            state = "canceled" if row["status"] in ("pending", "canceled") else "canceling"
            db.execute("UPDATE sensitivity_tasks SET status=?, updated_at=? WHERE task_id=?", (state, time.time(), task_id))
            return self._record(db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone())

    def finish(self, task_id, owner, *, report_id=None, error_code=None):
        if (report_id is None) == (error_code is None):
            raise ValueError("exactly one report_id or error_code is required")
        if report_id is not None and (not isinstance(report_id, str) or not re.fullmatch("[0-9a-f]{64}", report_id)):
            raise ValueError("invalid report identity")
        if error_code is not None and (not isinstance(error_code, str) or not re.fullmatch("[A-Z][A-Z0-9_]{0,127}", error_code)):
            raise ValueError("invalid error code")
        with self._connection() as db:
            row = db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None or row["owner"] != owner or row["status"] not in ("running", "canceling"):
                raise SensitivityTaskConflict("worker does not own an active analysis task")
            state = "canceled" if row["status"] == "canceling" else ("succeeded" if report_id else "failed")
            db.execute("UPDATE sensitivity_tasks SET status=?, report_id=?, error_code=?, updated_at=? WHERE task_id=?",
                (state, report_id if state == "succeeded" else None,
                 error_code if state == "failed" else None, time.time(), task_id))
            return self._record(db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone())

    def publish(self, task_id, owner, save_report):
        """Serialize cancel against publication. A crash can leave an orphan file,
        but cannot make a task successful before a verified report was saved.
        """
        with self._connection() as db:
            row = db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone()
            if row is None or row["owner"] != owner or row["status"] not in ("running", "canceling"):
                raise SensitivityTaskConflict("worker does not own an active analysis task")
            report_id = None
            state = "canceled"
            if row["status"] == "running":
                report_id = save_report()
                if not isinstance(report_id, str) or not re.fullmatch("[0-9a-f]{64}", report_id):
                    raise ValueError("invalid saved report identity")
                state = "succeeded"
            db.execute("UPDATE sensitivity_tasks SET status=?, report_id=?, error_code=NULL, updated_at=? WHERE task_id=?",
                       (state, report_id, time.time(), task_id))
            return self._record(db.execute("SELECT * FROM sensitivity_tasks WHERE task_id=?", (task_id,)).fetchone())
