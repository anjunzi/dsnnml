"""Persistent global index for verified, reusable stage checkpoints.

The index is advisory: callers must still validate the source manifest and
artifact integrity before importing a candidate into another run.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SAFE_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SAFE_MANIFEST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.json")
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")
_SUPPORTED_COMPONENTS = {
    "PODReducer",
    "DMDReducer",
    "KrylovReducer",
    "BalancedTruncationReducer",
    "GNNTopologyModel",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class CheckpointCandidate:
    """One structurally valid index hit; artifact validation is still pending."""

    source_job_id: str
    stages_root: Path
    manifest_path: Path


class CheckpointIndex:
    """Index reusable stage manifests by exact execution identity."""

    SCHEMA_VERSION = 1

    def __init__(self, jobs_root: str | Path):
        self.jobs_root = Path(jobs_root).resolve()
        self.jobs_root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_root / "checkpoint_index.sqlite3"
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_schema(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS checkpoint_index_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS stage_checkpoints (
                    source_job_id TEXT NOT NULL,
                    manifest_name TEXT NOT NULL,
                    component TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    execution_fingerprint TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    indexed_at TEXT NOT NULL,
                    PRIMARY KEY (source_job_id, manifest_name)
                );
                CREATE INDEX IF NOT EXISTS ix_stage_checkpoint_identity
                    ON stage_checkpoints (
                        component, node_id, execution_fingerprint,
                        finished_at DESC, indexed_at DESC
                    );
                """
            )
            connection.execute(
                "INSERT OR REPLACE INTO checkpoint_index_metadata(key, value) "
                "VALUES ('schema_version', ?)",
                (str(self.SCHEMA_VERSION),),
            )

    def _manifest_identity(self, manifest_path: Path) -> tuple[str, str] | None:
        try:
            resolved = manifest_path.resolve(strict=True)
            stages_root = resolved.parent
            job_root = stages_root.parent
            if (
                not resolved.is_file()
                or stages_root.name != "stages"
                or job_root.parent.resolve() != self.jobs_root
                or not _SAFE_JOB_ID.fullmatch(job_root.name)
                or not _SAFE_MANIFEST.fullmatch(resolved.name)
            ):
                return None
        except (OSError, ValueError):
            return None
        return job_root.name, resolved.name

    @staticmethod
    def _is_reusable(manifest: dict[str, Any]) -> bool:
        artifacts = manifest.get("artifacts")
        integrity = manifest.get("artifact_integrity")
        return bool(
            manifest.get("status") == "succeeded"
            and manifest.get("cache_reusable") is True
            and isinstance(artifacts, dict)
            and "checkpoint" in artifacts
            and isinstance(integrity, dict)
            and set(integrity) == set(artifacts)
            and isinstance(manifest.get("component"), str)
            and manifest.get("component") in _SUPPORTED_COMPONENTS
            and isinstance(manifest.get("node_id"), str)
            and manifest.get("node_id")
            and isinstance(manifest.get("execution_fingerprint"), str)
            and _FINGERPRINT.fullmatch(manifest["execution_fingerprint"])
        )

    def register(self, manifest_path: str | Path, manifest: dict[str, Any]) -> bool:
        """Register one reusable manifest without trusting its artifact bytes."""
        path = Path(manifest_path)
        identity = self._manifest_identity(path)
        if identity is None or not self._is_reusable(manifest):
            return False
        source_job_id, manifest_name = identity
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO stage_checkpoints (
                    source_job_id, manifest_name, component, node_id,
                    execution_fingerprint, finished_at, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_job_id, manifest_name) DO UPDATE SET
                    component = excluded.component,
                    node_id = excluded.node_id,
                    execution_fingerprint = excluded.execution_fingerprint,
                    finished_at = excluded.finished_at,
                    indexed_at = excluded.indexed_at
                """,
                (
                    source_job_id,
                    manifest_name,
                    manifest["component"],
                    manifest["node_id"],
                    manifest["execution_fingerprint"],
                    str(manifest.get("finished_at") or _utc_now()),
                    _utc_now(),
                ),
            )
        return True

    def candidates(
        self,
        *,
        component: str,
        node_id: str,
        execution_fingerprint: str,
        exclude_job_ids: set[str] | None = None,
        limit: int = 20,
    ) -> list[CheckpointCandidate]:
        """Return newest structural matches; stale rows are removed eagerly."""
        if limit <= 0:
            return []
        excluded = set(exclude_job_ids or set())
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source_job_id, manifest_name
                FROM stage_checkpoints
                WHERE component = ? AND node_id = ?
                    AND execution_fingerprint = ?
                ORDER BY finished_at DESC, indexed_at DESC, source_job_id DESC
                LIMIT ?
                """,
                (component, node_id, execution_fingerprint, int(limit)),
            ).fetchall()

        candidates: list[CheckpointCandidate] = []
        for row in rows:
            source_job_id = str(row["source_job_id"])
            manifest_name = str(row["manifest_name"])
            if source_job_id in excluded:
                continue
            manifest_path = (
                self.jobs_root / source_job_id / "stages" / manifest_name
            )
            identity = self._manifest_identity(manifest_path)
            if identity != (source_job_id, manifest_name):
                self.discard(source_job_id, manifest_name)
                continue
            candidates.append(
                CheckpointCandidate(
                    source_job_id=source_job_id,
                    stages_root=manifest_path.parent,
                    manifest_path=manifest_path,
                )
            )
        return candidates

    def discard(self, source_job_id: str, manifest_name: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM stage_checkpoints "
                "WHERE source_job_id = ? AND manifest_name = ?",
                (source_job_id, manifest_name),
            )

    def rebuild(self) -> int:
        """Rebuild the index from persisted manifests during service startup."""
        with self._connect() as connection:
            connection.execute("DELETE FROM stage_checkpoints")
        registered = 0
        for manifest_path in self.jobs_root.glob("*/stages/*.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(manifest, dict) and self.register(manifest_path, manifest):
                registered += 1
        return registered

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM stage_checkpoints"
            ).fetchone()
        return int(row["count"]) if row is not None else 0
