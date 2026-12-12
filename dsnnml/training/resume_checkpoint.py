"""Crash-safe, identity-bound checkpoints for an in-progress training node."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import re
import typing as _typing
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from dsnnml._paths import io_path
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.checkpoint_integrity import checkpoint_identity, inspect_checkpoint


@dataclass(frozen=True)
class CheckpointRestore:
    """Validated restore outcome, including the source actually selected."""

    payload: _typing.Union[_typing.Dict[str, Any], None]
    status: str
    source_job_id: str = ""


class RunCheckpointStore:
    """Persist one recoverable epoch generation plus an atomic JSON pointer.

    An optional bound write guard covers directory creation, save and clear;
    an independent optional read guard covers load and restore. Neither is an
    exclusive lease. Per-call guards add restrictions, never replace a bound policy.
    """

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        root: _typing.Union[str, Path],
        *,
        component: str,
        node_id: str,
        execution_fingerprint: str,
        run_id: str = "",
        checkpoint_index: _typing.Union[CheckpointIndex, None] = None,
        write_guard: _typing.Optional[_typing.Callable[[Path], None]] = None,
        read_guard: _typing.Optional[_typing.Callable[[Path], None]] = None,
    ):
        self.root = Path(root)
        self._write_guard = write_guard
        self._read_guard = read_guard
        if write_guard is not None:
            write_guard(self.root)
        io_path(self.root).mkdir(parents=True, exist_ok=True)
        self.component = component
        self.node_id = node_id
        self.execution_fingerprint = execution_fingerprint
        self.run_id = run_id
        self.checkpoint_index = checkpoint_index
        self._stem, _expected = checkpoint_identity(component, node_id, execution_fingerprint)
        self.manifest_path = self.root / f"{self._stem}-resume.json"

    def _write_access_guard(self, extra):
        """Bound write policy cannot be replaced by an individual call's guard."""
        if self._write_guard is None:
            return extra
        if extra is None or extra is self._write_guard:
            return self._write_guard

        def combined(path):
            self._write_guard(path)
            extra(path)

        return combined

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with io_path(path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_json(path: Path, payload: _typing.Dict[str, Any], *,
                     access_guard: _typing.Optional[_typing.Callable[[Path], None]] = None) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        if access_guard is not None:
            access_guard(path)
            access_guard(temporary)
        io_path(temporary).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        if access_guard is not None:
            access_guard(temporary)
            access_guard(path)
        os.replace(io_path(temporary), io_path(path))

    def save(
        self,
        payload: _typing.Dict[str, Any],
        *,
        completed_epoch: int,
        completed_batches: _typing.Union[int, None] = None,
        access_guard: _typing.Optional[_typing.Callable[[Path], None]] = None,
    ) -> Path:
        access_guard = self._write_access_guard(access_guard)
        if completed_batches is not None and (type(completed_batches) is not int or completed_batches < 0):
            raise ValueError("completed_batches must be a nonnegative integer")
        generation = f"{self._stem}-{uuid.uuid4().hex}.pt"
        checkpoint_path = self.root / generation
        temporary = checkpoint_path.with_name(f".{generation}.tmp")
        checkpoint = {
            **payload,
            "schema_version": self.SCHEMA_VERSION,
            "kind": "in_progress_training",
            "component": self.component,
            "node_id": self.node_id,
            "execution_fingerprint": self.execution_fingerprint,
            "completed_epoch": int(completed_epoch),
        }
        if completed_batches is not None:
            checkpoint["completed_batches"] = completed_batches
        if access_guard is not None:
            access_guard(self.root)
            access_guard(temporary)
        with io_path(temporary).open("wb") as stream:
            torch.save(checkpoint, stream)
        if access_guard is not None:
            access_guard(temporary)
            access_guard(checkpoint_path)
        os.replace(io_path(temporary), io_path(checkpoint_path))
        if access_guard is not None:
            access_guard(checkpoint_path)
        manifest = {
            "schema_version": self.SCHEMA_VERSION,
            "kind": "in_progress_training",
            "component": self.component,
            "node_id": self.node_id,
            "execution_fingerprint": self.execution_fingerprint,
            "completed_epoch": int(completed_epoch),
            "checkpoint_file": generation,
            "size_bytes": io_path(checkpoint_path).stat().st_size,
            "sha256": self._sha256(checkpoint_path),
        }
        if completed_batches is not None:
            manifest["completed_batches"] = completed_batches
        if access_guard is None:
            self._atomic_json(self.manifest_path, manifest)
            self._prune_except(checkpoint_path)
        else:
            self._atomic_json(self.manifest_path, manifest, access_guard=access_guard)
            self._prune_except(checkpoint_path, access_guard=access_guard)
            access_guard(self.manifest_path)
            access_guard(checkpoint_path)
        if self.checkpoint_index is not None:
            if access_guard is not None:
                access_guard(self.checkpoint_index.db_path)
            self.checkpoint_index.register_epoch(self.manifest_path, manifest)
        return checkpoint_path

    def _prune_except(self, active: Path, *,
                      access_guard: _typing.Optional[_typing.Callable[[Path], None]] = None) -> None:
        pattern = re.compile(
            rf"^{re.escape(self._stem)}-[0-9a-f]{{32}}\.pt$"
        )
        if access_guard is not None:
            access_guard(self.root)
        for entry in io_path(self.root).iterdir():
            # Keep identity comparisons in the caller's path representation;
            # an extended-path entry must not make the active file look stale.
            candidate = self.root / entry.name
            if access_guard is not None:
                access_guard(candidate)
            if (
                candidate != active
                and io_path(candidate).is_file()
                and pattern.fullmatch(candidate.name)
            ):
                if access_guard is not None:
                    access_guard(candidate)
                try:
                    io_path(candidate).unlink()
                except OSError:
                    continue

    def load(
        self,
        source_root: _typing.Union[_typing.Union[str, Path], None],
        *,
        read_guard: _typing.Optional[_typing.Callable[[Path], None]] = None,
    ) -> _typing.Tuple[_typing.Union[_typing.Dict[str, Any], None], str]:
        bound = self._read_guard
        extra = read_guard
        if bound is not None:
            if extra is None or extra is bound:
                read_guard = bound
            else:
                def combined(path):
                    bound(path)
                    extra(path)
                read_guard = combined
        observed = set()

        def guard(path):
            observed.add(path)
            if read_guard is not None:
                read_guard(path)

        def recheck():
            if read_guard is not None:
                for path in observed:
                    read_guard(path)

        checkpoint_path, manifest, status = inspect_checkpoint(
            source_root, self.component, self.node_id, self.execution_fingerprint,
            read_guard=guard if read_guard is not None else None,
        )
        # Integrity inspection converts some read errors into status codes.
        # Recheck every observed path so protection refusal cannot be mistaken
        # for an absent checkpoint by a caller's existing fallback policy.
        recheck()
        if checkpoint_path is None:
            return None, status
        _stem, expected = checkpoint_identity(self.component, self.node_id, self.execution_fingerprint)

        try:
            checkpoint = torch.load(
                io_path(checkpoint_path),
                map_location="cpu",
                weights_only=True,
            )
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError, IndexError):
            # Keep weights_only=True even for legacy or malformed archives.
            recheck()
            return None, "checkpoint_load_failed"
        recheck()
        if not isinstance(checkpoint, dict):
            return None, "checkpoint_invalid"
        for key, value in expected.items():
            if checkpoint.get(key) != value:
                return None, f"checkpoint_{key}_mismatch"
        if checkpoint.get("completed_epoch") != manifest.get(
            "completed_epoch"
        ):
            return None, "checkpoint_epoch_mismatch"
        if checkpoint.get("completed_batches") != manifest.get("completed_batches"):
            return None, "checkpoint_batch_mismatch"
        return checkpoint, "restored"

    def restore(
        self,
        source_root: _typing.Union[_typing.Union[str, Path], None],
        *,
        source_job_id: str = "",
    ) -> CheckpointRestore:
        """Prefer the direct source, then select a verified global candidate."""
        payload, direct_status = self.load(source_root)
        if payload is not None:
            return CheckpointRestore(payload, direct_status, source_job_id)
        if self.checkpoint_index is None:
            return CheckpointRestore(None, direct_status)

        excluded = {value for value in (self.run_id, source_job_id) if value}
        policies = {}
        if self._read_guard is not None:
            policies["read_guard"] = self._read_guard
        if self._write_guard is not None:
            policies["write_guard"] = self._write_guard
        candidates = self.checkpoint_index.epoch_candidates(
            component=self.component,
            node_id=self.node_id,
            execution_fingerprint=self.execution_fingerprint,
            exclude_job_ids=excluded,
            **policies,
        )
        global_status = ""
        for candidate in candidates:
            payload, status = self.load(candidate.checkpoint_root)
            if payload is not None:
                return CheckpointRestore(
                    payload,
                    status,
                    candidate.source_job_id,
                )
            if self._read_guard is not None:
                self._read_guard(candidate.manifest_path)
            if self._write_guard is not None:
                self._write_guard(self.checkpoint_index.db_path)
            self.checkpoint_index.discard_epoch(
                candidate.source_job_id,
                candidate.manifest_path.name,
            )
            global_status = (
                "global_checkpoint_index_invalid:"
                f"{candidate.source_job_id}:{status}"
            )
        if source_root is not None:
            return CheckpointRestore(None, direct_status)
        return CheckpointRestore(None, global_status or direct_status)

    def clear(self, *, access_guard: _typing.Optional[_typing.Callable[[Path], None]] = None) -> None:
        """Optional guarded cleanup; callers without a guard retain prior policy."""
        access_guard = self._write_access_guard(access_guard)

        def guard(path):
            if access_guard is not None:
                access_guard(path)

        def discard_index():
            if self.checkpoint_index is not None and self.run_id:
                if access_guard is not None:
                    guard(self.checkpoint_index.db_path)
                self.checkpoint_index.discard_epoch(self.run_id, self.manifest_path.name)

        guard(self.root)
        guard(self.manifest_path)
        if access_guard is None:
            discard_index()
        try:
            manifest = json.loads(
                io_path(self.manifest_path).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            manifest = {}
        guard(self.manifest_path)
        checkpoint_file = (
            manifest.get("checkpoint_file")
            if isinstance(manifest, dict)
            else None
        )
        candidate = self.root / checkpoint_file if isinstance(checkpoint_file, str) else None
        if candidate is not None and candidate.parent != self.root:
            candidate = None
        if access_guard is not None:
            # Do not discard advisory provenance before protected metadata and
            # payload paths have been checked. This is not an exclusive lease.
            guard(self.root)
            guard(self.manifest_path)
            if candidate is not None:
                guard(candidate)
            discard_index()
        if candidate is not None:
            guard(candidate)
            try:
                io_path(candidate).unlink()
            except FileNotFoundError:
                pass
        guard(self.manifest_path)
        try:
            io_path(self.manifest_path).unlink()
        except FileNotFoundError:
            pass
