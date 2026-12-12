"""Bounded latest-record storage in an algorithm-owned directory.

This stores JSON, not trusted model state. The controller must validate its own
snapshot contract after reading. No migrations, arbitrary file imports or TTL.
"""

import hashlib
import json
import math
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .storage_scope import ManagedStorageError, require_independent_path

MAX_RECORD_BYTES = 16 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_RECORDS = 256


class TransitionStoreError(ValueError):
    pass


class TransitionStoreConflict(TransitionStoreError):
    pass


def _independent(path):
    try:
        require_independent_path(path)
    except ManagedStorageError as exc:
        # Preserve the storage failure contract: live controllers must become
        # unavailable, not leak an uncaught ValueError and remain reusable.
        raise TransitionStoreError(str(exc)) from exc


def _identity(value):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{32}", value) is None:
        raise TransitionStoreError("双轨持久ID必须为32位小写十六进制")


def _revision(value):
    if type(value) is not int or not 0 <= value < 2**31:
        raise TransitionStoreError("双轨存储版本无效")


def _json_bytes(payload):
    if not isinstance(payload, dict):
        raise TransitionStoreError("双轨记录必须为JSON对象")
    remaining = [100000]

    def check(value, depth=0):
        remaining[0] -= 1
        if depth > 16 or remaining[0] < 0:
            raise TransitionStoreError("双轨记录结构超过预算")
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TransitionStoreError("双轨记录键须为字符串")
            for key, item in value.items():
                check(key, depth + 1)
                check(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                check(item, depth + 1)
        elif value is None or type(value) is bool:
            pass
        elif type(value) is str:
            if len(value) > MAX_RECORD_BYTES:
                raise TransitionStoreError("双轨记录文字超过预算")
        elif type(value) is int:
            if not -(2**63) <= value < 2**63:
                raise TransitionStoreError("双轨记录整数超限")
        elif type(value) is float and math.isfinite(value):
            pass
        else:
            raise TransitionStoreError("双轨记录包含非JSON或非有限值")

    check(payload)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                     ensure_ascii=True, allow_nan=False).encode("ascii")
    if len(raw) > MAX_RECORD_BYTES:
        raise TransitionStoreError("双轨记录超过字节预算")
    return raw


class TransitionCheckpointStore:
    """CAS commits fence stale writers; they do not lease a live controller."""

    def __init__(self, root):
        self.root = Path(root).absolute()
        _independent(self.root)
        if self.root.resolve() != self.root:
            raise TransitionStoreError("双轨存储目录不得重定向")
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "transitions.sqlite3"
        existed = self.path.exists()
        with self._connect(creating=True) as connection:
            connection.execute("BEGIN IMMEDIATE")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and not existed:
                connection.execute("CREATE TABLE transitions (id TEXT PRIMARY KEY, revision INTEGER NOT NULL, "
                    "status TEXT NOT NULL, digest TEXT, payload BLOB)")
                connection.execute("PRAGMA user_version=1")
            elif version != 1:
                raise TransitionStoreError("双轨存储版本不支持；不自动迁移")

    @contextmanager
    def _connect(self, creating=False):
        _independent(self.root)
        if (self.root.resolve(strict=True) != self.root or self.path.resolve() != self.path
                or self.path.is_symlink() or not creating and not self.path.is_file()):
            raise TransitionStoreError("双轨存储位置不可安全使用")
        connection = sqlite3.connect(str(self.path), timeout=5)
        try:
            connection.execute("PRAGMA synchronous=FULL")
            with connection:
                yield connection
        finally:
            connection.close()

    def save(self, identity, payload, *, expected_revision=None):
        _identity(identity)
        if expected_revision is not None:
            _revision(expected_revision)
        raw = _json_bytes(payload)
        digest = hashlib.sha256(raw).hexdigest()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            old = connection.execute("SELECT revision,status,length(payload) FROM transitions WHERE id=?", (identity,)).fetchone()
            if ((expected_revision is None and old is not None) or
                    (expected_revision is not None and (old is None or old[:2] != (expected_revision, "active")))):
                raise TransitionStoreConflict("双轨记录已变化或已关闭")
            count, total = connection.execute("SELECT count(*),coalesce(sum(length(payload)),0) FROM transitions").fetchone()
            previous_size = (old[2] or 0) if old else 0
            if (old is None and count >= MAX_RECORDS or
                    total - previous_size + len(raw) > MAX_TOTAL_BYTES):
                raise TransitionStoreError("双轨持久存储容量已满")
            revision = 0 if old is None else old[0] + 1
            _revision(revision)
            connection.execute("INSERT OR REPLACE INTO transitions VALUES (?,?,?,?,?)",
                               (identity, revision, "active", digest, raw))
        return revision

    def read(self, identity):
        _identity(identity)
        with self._connect() as connection:
            row = connection.execute("SELECT revision,status,digest,length(payload),substr(payload,1,?) "
                "FROM transitions WHERE id=?", (MAX_RECORD_BYTES + 1, identity)).fetchone()
        if row is None:
            raise TransitionStoreError("未知双轨持久记录")
        revision, status, digest, size, raw = row
        _revision(revision)
        if status == "closed" and size is None and digest is None:
            return dict(revision=revision, status=status, payload=None)
        if (status != "active" or type(size) is not int or not 0 < size <= MAX_RECORD_BYTES
                or not isinstance(raw, bytes) or len(raw) != size or hashlib.sha256(raw).hexdigest() != digest):
            raise TransitionStoreError("双轨记录大小或摘要无效")
        try:
            payload = json.loads(raw)
            if _json_bytes(payload) != raw:
                raise TransitionStoreError("双轨记录不是规范JSON")
        except (ValueError, UnicodeError, RecursionError) as exc:
            raise TransitionStoreError("双轨记录格式无效") from exc
        return dict(revision=revision, status=status, payload=payload)

    def assert_current(self, identity, expected_revision):
        """Check fencing metadata without materializing the snapshot payload."""
        _identity(identity)
        _revision(expected_revision)
        with self._connect() as connection:
            row = connection.execute("SELECT revision,status FROM transitions WHERE id=?", (identity,)).fetchone()
        if row != (expected_revision, "active"):
            raise TransitionStoreConflict("双轨持久版本已变化或关闭")

    def close(self, identity, *, expected_revision):
        _identity(identity)
        _revision(expected_revision)
        _revision(expected_revision + 1)
        with self._connect() as connection:
            changed = connection.execute("UPDATE transitions SET revision=revision+1,status='closed',"
                "digest=NULL,payload=NULL WHERE id=? AND revision=? AND status='active'",
                (identity, expected_revision)).rowcount
            if changed != 1:
                raise TransitionStoreConflict("双轨记录已变化或已关闭")
        return expected_revision + 1

    def active_ids(self):
        with self._connect() as connection:
            rows = connection.execute("SELECT id FROM transitions WHERE status='active' ORDER BY id LIMIT ?",
                                      (MAX_RECORDS + 1,)).fetchall()
        if len(rows) > MAX_RECORDS:
            raise TransitionStoreError("双轨记录数量超限")
        for row in rows:
            _identity(row[0])
        return [row[0] for row in rows]
