"""Persistent global index for verified, reusable stage and epoch checkpoints.

The index is advisory: callers must still validate the source manifest and
artifact integrity before importing a candidate into another run.
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import typing as _typing
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dsnnml._paths import io_path

_SAFE_JOB_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SAFE_MANIFEST = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.json")
_FINGERPRINT = re.compile(r"[0-9a-f]{64}")
_EPOCH_CHECKPOINT = re.compile(r"[0-9a-f]{20}-[0-9a-f]{32}\.pt")
_SUPPORTED_COMPONENTS = {
    "PODReducer",
    "DMDReducer",
    "KrylovReducer",
    "BalancedTruncationReducer",
    "GNNTopologyModel",
}
_EPOCH_COMPONENTS = {
    "JointTemporalField",
    "LSTMBlackbox",
    "GNNTopologyModel",
    "FieldSurrogate",
    "TransformerAnomalyDetector",
    "CNNFieldEncoder",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _enable_wal(connection, *, timeout_seconds=30):
    """WAL promotion can return BUSY immediately despite SQLite busy_timeout."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            connection.execute("PRAGMA journal_mode = WAL").fetchone()
            return
        except sqlite3.OperationalError as error:
            remaining = deadline - time.monotonic()
            if str(error) != "database is locked" or remaining <= 0:
                raise
            time.sleep(min(0.01, remaining))


@dataclass(frozen=True)
class CheckpointCandidate:
    """One structurally valid index hit; artifact validation is still pending."""

    source_job_id: str
    stages_root: Path
    manifest_path: Path


@dataclass(frozen=True)
class EpochCheckpointCandidate:
    """One in-progress epoch manifest selected by exact training identity."""

    source_job_id: str
    checkpoint_root: Path
    manifest_path: Path
    completed_epoch: int


@dataclass(frozen=True)
class EpochPruneReport:
    """Observable result of one conservative epoch-retention pass."""

    rows_scanned: int = 0
    rows_removed: int = 0
    manifests_removed: int = 0
    checkpoint_files_removed: int = 0
    bytes_reclaimed: int = 0

    def to_dict(self) -> _typing.Dict[str, int]:
        return {
            "rows_scanned": self.rows_scanned,
            "rows_removed": self.rows_removed,
            "manifests_removed": self.manifests_removed,
            "checkpoint_files_removed": self.checkpoint_files_removed,
            "bytes_reclaimed": self.bytes_reclaimed,
        }


class CheckpointIndex:
    """Index reusable stage and epoch manifests by exact execution identity."""

    SCHEMA_VERSION = 1

    def __init__(self, jobs_root: _typing.Union[str, Path]):
        self.jobs_root = Path(jobs_root).resolve()
        io_path(self.jobs_root).mkdir(parents=True, exist_ok=True)
        self.db_path = self.jobs_root / "checkpoint_index.sqlite3"
        self._initialize_schema()

    def _connect(self) -> sqlite3.Connection:
        # Keep logical paths stable; only the OS-facing path needs the Windows prefix.
        connection = sqlite3.connect(io_path(self.db_path), timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def _initialize_schema(self) -> None:
        with closing(self._connect()) as connection, connection:
            _enable_wal(connection)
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
                CREATE TABLE IF NOT EXISTS epoch_checkpoints (
                    source_job_id TEXT NOT NULL,
                    manifest_name TEXT NOT NULL,
                    component TEXT NOT NULL,
                    node_id TEXT NOT NULL,
                    execution_fingerprint TEXT NOT NULL,
                    completed_epoch INTEGER NOT NULL,
                    indexed_at TEXT NOT NULL,
                    PRIMARY KEY (source_job_id, manifest_name)
                );
                CREATE INDEX IF NOT EXISTS ix_epoch_checkpoint_identity
                    ON epoch_checkpoints (
                        component, node_id, execution_fingerprint,
                        completed_epoch DESC, indexed_at DESC
                    );
                """
            )
            connection.execute(
                "INSERT OR REPLACE INTO checkpoint_index_metadata(key, value) "
                "VALUES ('schema_version', ?)",
                (str(self.SCHEMA_VERSION),),
            )

    def _manifest_identity(self, manifest_path: Path) -> _typing.Union[_typing.Tuple[str, str], None]:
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

    def _epoch_manifest_identity(
        self,
        manifest_path: Path,
    ) -> _typing.Union[_typing.Tuple[str, str], None]:
        try:
            resolved = manifest_path.resolve(strict=True)
            checkpoint_root = resolved.parent
            checkpoints_dir = checkpoint_root.parent
            job_root = checkpoints_dir.parent
            if (
                not resolved.is_file()
                or checkpoint_root.name != "in_progress"
                or checkpoints_dir.name != "checkpoints"
                or job_root.parent.resolve() != self.jobs_root
                or not _SAFE_JOB_ID.fullmatch(job_root.name)
                or not _SAFE_MANIFEST.fullmatch(resolved.name)
            ):
                return None
        except (OSError, ValueError):
            return None
        return job_root.name, resolved.name

    @staticmethod
    def _is_reusable(manifest: _typing.Dict[str, Any]) -> bool:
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

    def register(self, manifest_path: _typing.Union[str, Path], manifest: _typing.Dict[str, Any]) -> bool:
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
        exclude_job_ids: _typing.Union[_typing.Set[str], None] = None,
        limit: int = 20,
    ) -> _typing.List[CheckpointCandidate]:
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

        candidates: _typing.List[CheckpointCandidate] = []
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

    def register_epoch(
        self,
        manifest_path: _typing.Union[str, Path],
        manifest: _typing.Dict[str, Any],
    ) -> bool:
        """Register one in-progress epoch pointer after its atomic write."""
        identity = self._epoch_manifest_identity(Path(manifest_path))
        completed_epoch = manifest.get("completed_epoch")
        reusable = bool(
            manifest.get("schema_version") == "1.0"
            and manifest.get("kind") == "in_progress_training"
            and manifest.get("component") in _EPOCH_COMPONENTS
            and isinstance(manifest.get("node_id"), str)
            and manifest.get("node_id")
            and isinstance(manifest.get("execution_fingerprint"), str)
            and _FINGERPRINT.fullmatch(manifest["execution_fingerprint"])
            and isinstance(completed_epoch, int)
            and not isinstance(completed_epoch, bool)
            and (completed_epoch >= 1 or (
                completed_epoch == 0 and manifest.get("component") == "CNNFieldEncoder"
                and type(manifest.get("completed_batches")) is int
                and manifest["completed_batches"] > 0
            ))
        )
        if identity is None or not reusable:
            return False
        source_job_id, manifest_name = identity
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO epoch_checkpoints (
                    source_job_id, manifest_name, component, node_id,
                    execution_fingerprint, completed_epoch, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_job_id, manifest_name) DO UPDATE SET
                    component = excluded.component,
                    node_id = excluded.node_id,
                    execution_fingerprint = excluded.execution_fingerprint,
                    completed_epoch = excluded.completed_epoch,
                    indexed_at = excluded.indexed_at
                """,
                (
                    source_job_id,
                    manifest_name,
                    manifest["component"],
                    manifest["node_id"],
                    manifest["execution_fingerprint"],
                    completed_epoch,
                    _utc_now(),
                ),
            )
        return True

    def epoch_candidates(
        self,
        *,
        component: str,
        node_id: str,
        execution_fingerprint: str,
        exclude_job_ids: _typing.Union[_typing.Set[str], None] = None,
        limit: int = 20,
        read_guard=None,
        write_guard=None,
    ) -> _typing.List[EpochCheckpointCandidate]:
        """Return epoch pointers; optional policies guard reads and stale-row writes."""
        if limit <= 0:
            return []
        excluded = set(exclude_job_ids or set())
        if read_guard is not None:
            read_guard(self.db_path)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source_job_id, manifest_name, completed_epoch
                FROM epoch_checkpoints
                WHERE component = ? AND node_id = ?
                    AND execution_fingerprint = ?
                ORDER BY completed_epoch DESC, indexed_at DESC,
                    source_job_id DESC
                LIMIT ?
                """,
                (
                    component,
                    node_id,
                    execution_fingerprint,
                    int(limit + len(excluded)),
                ),
            ).fetchall()
        if read_guard is not None:
            read_guard(self.db_path)
        candidates: _typing.List[EpochCheckpointCandidate] = []
        for row in rows:
            source_job_id = str(row["source_job_id"])
            manifest_name = str(row["manifest_name"])
            if source_job_id in excluded:
                continue
            manifest_path = (
                self.jobs_root
                / source_job_id
                / "checkpoints"
                / "in_progress"
                / manifest_name
            )
            if read_guard is not None:
                read_guard(manifest_path)
            identity = self._epoch_manifest_identity(manifest_path)
            # Identity checks normalize I/O failures; never normalize an access
            # refusal into a stale row eligible for advisory-index deletion.
            if read_guard is not None:
                read_guard(manifest_path)
            if identity != (
                source_job_id,
                manifest_name,
            ):
                if write_guard is not None:
                    write_guard(self.db_path)
                self.discard_epoch(source_job_id, manifest_name)
                continue
            candidates.append(
                EpochCheckpointCandidate(
                    source_job_id=source_job_id,
                    checkpoint_root=manifest_path.parent,
                    manifest_path=manifest_path,
                    completed_epoch=int(row["completed_epoch"]),
                )
            )
            if len(candidates) >= limit:
                break
        return candidates

    def discard_epoch(self, source_job_id: str, manifest_name: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM epoch_checkpoints "
                "WHERE source_job_id = ? AND manifest_name = ?",
                (source_job_id, manifest_name),
            )

    def _remove_epoch_files(
        self,
        row: sqlite3.Row,
        manifest_path: Path,
    ) -> _typing.Tuple[bool, int, int, int]:
        """Delete only a manifest-bound local file; never follow unsafe input."""
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return True, 0, 0, 0
        expected = {
            "component": str(row["component"]),
            "node_id": str(row["node_id"]),
            "execution_fingerprint": str(row["execution_fingerprint"]),
            "completed_epoch": int(row["completed_epoch"]),
        }
        if not isinstance(manifest, dict) or any(
            manifest.get(key) != value for key, value in expected.items()
        ):
            return True, 0, 0, 0
        checkpoint_file = manifest.get("checkpoint_file")
        if not isinstance(checkpoint_file, str) or not _EPOCH_CHECKPOINT.fullmatch(
            checkpoint_file
        ):
            return True, 0, 0, 0
        checkpoint_path = manifest_path.parent / checkpoint_file
        # A long Windows path must not be mistaken for a missing checkpoint.
        # Keep the plain path for identity; adapt only filesystem operations.
        checkpoint_io = io_path(checkpoint_path)
        try:
            if checkpoint_io.is_symlink():
                return True, 0, 0, 0
            if checkpoint_path.parent.resolve() != manifest_path.parent.resolve():
                return True, 0, 0, 0
            size = checkpoint_io.stat().st_size
            checkpoint_exists = True
        except FileNotFoundError:
            size = 0
            checkpoint_exists = False
        except OSError:
            return False, 0, 0, 0
        checkpoint_removed = 0
        if checkpoint_exists:
            try:
                checkpoint_io.unlink()
                checkpoint_removed = 1
            except OSError:
                return False, 0, 0, 0
        try:
            manifest_path.unlink()
            manifest_removed = 1
        except FileNotFoundError:
            manifest_removed = 0
        except OSError:
            return True, 0, checkpoint_removed, size if checkpoint_removed else 0
        return True, manifest_removed, checkpoint_removed, size if checkpoint_removed else 0

    def prune_epochs(
        self,
        *,
        max_candidates_per_identity: int,
        max_age_days: int,
        protected_job_ids: _typing.Union[_typing.Set[str], None] = None,
    ) -> EpochPruneReport:
        """Remove old overflow candidates while retaining recent recovery depth.

        A candidate is deleted only when it is both older than ``max_age_days``
        and ranked below the newest ``max_candidates_per_identity`` entries for
        its exact component/node/fingerprint identity. Protected jobs never
        consume that quota and are never deleted.
        """
        if (
            isinstance(max_candidates_per_identity, bool)
            or max_candidates_per_identity <= 0
        ):
            raise ValueError("max_candidates_per_identity must be greater than zero")
        if isinstance(max_age_days, bool) or max_age_days <= 0:
            raise ValueError("max_age_days must be greater than zero")
        protected = set(protected_job_ids or set())
        cutoff = datetime.now(timezone.utc) - timedelta(days=max_age_days)
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT source_job_id, manifest_name, component, node_id,
                    execution_fingerprint, completed_epoch, indexed_at
                FROM epoch_checkpoints
                ORDER BY component, node_id, execution_fingerprint,
                    completed_epoch DESC, indexed_at DESC, source_job_id DESC
                """
            ).fetchall()

        retained: _typing.Dict[_typing.Tuple[str, str, str], int] = {}
        rows_removed = 0
        manifests_removed = 0
        checkpoint_files_removed = 0
        bytes_reclaimed = 0
        for row in rows:
            source_job_id = str(row["source_job_id"])
            manifest_name = str(row["manifest_name"])
            manifest_path = (
                self.jobs_root
                / source_job_id
                / "checkpoints"
                / "in_progress"
                / manifest_name
            )
            if self._epoch_manifest_identity(manifest_path) != (
                source_job_id,
                manifest_name,
            ):
                self.discard_epoch(source_job_id, manifest_name)
                rows_removed += 1
                continue
            identity = (
                str(row["component"]),
                str(row["node_id"]),
                str(row["execution_fingerprint"]),
            )
            if source_job_id in protected:
                continue
            rank = retained.get(identity, 0)
            retained[identity] = rank + 1
            if rank < max_candidates_per_identity:
                continue
            try:
                modified_at = datetime.fromtimestamp(
                    manifest_path.stat().st_mtime,
                    timezone.utc,
                )
            except OSError:
                self.discard_epoch(source_job_id, manifest_name)
                rows_removed += 1
                continue
            if modified_at > cutoff:
                continue
            safe_to_discard, manifests, checkpoints, reclaimed = (
                self._remove_epoch_files(row, manifest_path)
            )
            if not safe_to_discard:
                continue
            self.discard_epoch(source_job_id, manifest_name)
            rows_removed += 1
            manifests_removed += manifests
            checkpoint_files_removed += checkpoints
            bytes_reclaimed += reclaimed
        return EpochPruneReport(
            rows_scanned=len(rows),
            rows_removed=rows_removed,
            manifests_removed=manifests_removed,
            checkpoint_files_removed=checkpoint_files_removed,
            bytes_reclaimed=bytes_reclaimed,
        )

    def rebuild(self) -> int:
        """Rebuild the index from persisted manifests during service startup."""
        with self._connect() as connection:
            connection.execute("DELETE FROM stage_checkpoints")
            connection.execute("DELETE FROM epoch_checkpoints")
        registered = 0
        for manifest_path in self.jobs_root.glob("*/stages/*.json"):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(manifest, dict) and self.register(manifest_path, manifest):
                registered += 1
        for manifest_path in self.jobs_root.glob(
            "*/checkpoints/in_progress/*-resume.json"
        ):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue
            if isinstance(manifest, dict) and self.register_epoch(
                manifest_path,
                manifest,
            ):
                registered += 1
        return registered

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM stage_checkpoints"
            ).fetchone()
        return int(row["count"]) if row is not None else 0

    def epoch_count(self) -> int:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS count FROM epoch_checkpoints"
            ).fetchone()
        return int(row["count"]) if row is not None else 0
