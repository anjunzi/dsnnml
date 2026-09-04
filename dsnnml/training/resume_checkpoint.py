"""Crash-safe, identity-bound checkpoints for an in-progress training node."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

import torch


class RunCheckpointStore:
    """Persist one recoverable epoch generation plus an atomic JSON pointer."""

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        root: str | Path,
        *,
        component: str,
        node_id: str,
        execution_fingerprint: str,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.component = component
        self.node_id = node_id
        self.execution_fingerprint = execution_fingerprint
        identity = f"{component}\0{node_id}".encode()
        self._stem = hashlib.sha256(identity).hexdigest()[:20]
        self.manifest_path = self.root / f"{self._stem}-resume.json"

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, path)

    def save(
        self,
        payload: dict[str, Any],
        *,
        completed_epoch: int,
    ) -> Path:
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
        torch.save(checkpoint, temporary)
        os.replace(temporary, checkpoint_path)
        manifest = {
            "schema_version": self.SCHEMA_VERSION,
            "kind": "in_progress_training",
            "component": self.component,
            "node_id": self.node_id,
            "execution_fingerprint": self.execution_fingerprint,
            "completed_epoch": int(completed_epoch),
            "checkpoint_file": generation,
            "size_bytes": checkpoint_path.stat().st_size,
            "sha256": self._sha256(checkpoint_path),
        }
        self._atomic_json(self.manifest_path, manifest)
        self._prune_except(checkpoint_path)
        return checkpoint_path

    def _prune_except(self, active: Path) -> None:
        pattern = re.compile(
            rf"^{re.escape(self._stem)}-[0-9a-f]{{32}}\.pt$"
        )
        for candidate in self.root.iterdir():
            if (
                candidate != active
                and candidate.is_file()
                and pattern.fullmatch(candidate.name)
            ):
                try:
                    candidate.unlink()
                except OSError:
                    continue

    def load(
        self,
        source_root: str | Path | None,
    ) -> tuple[dict[str, Any] | None, str]:
        if source_root is None:
            return None, "not_requested"
        try:
            source = Path(source_root).resolve(strict=True)
        except (OSError, ValueError):
            return None, "source_missing"
        if not source.is_dir():
            return None, "source_missing"
        manifest_path = source / self.manifest_path.name
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None, "manifest_not_found"
        except (OSError, json.JSONDecodeError):
            return None, "manifest_unreadable"
        if not isinstance(manifest, dict):
            return None, "manifest_invalid"

        expected = {
            "schema_version": self.SCHEMA_VERSION,
            "kind": "in_progress_training",
            "component": self.component,
            "node_id": self.node_id,
            "execution_fingerprint": self.execution_fingerprint,
        }
        mismatch = next(
            (
                key
                for key, value in expected.items()
                if manifest.get(key) != value
            ),
            None,
        )
        if mismatch is not None:
            return None, f"{mismatch}_mismatch"

        checkpoint_file = manifest.get("checkpoint_file")
        pattern = re.compile(
            rf"^{re.escape(self._stem)}-[0-9a-f]{{32}}\.pt$"
        )
        if not isinstance(checkpoint_file, str) or not pattern.fullmatch(
            checkpoint_file
        ):
            return None, "checkpoint_name_invalid"
        try:
            checkpoint_path = (source / checkpoint_file).resolve(strict=True)
            checkpoint_path.relative_to(source)
        except (OSError, ValueError):
            return None, "checkpoint_missing_or_external"
        if not checkpoint_path.is_file():
            return None, "checkpoint_missing_or_external"
        if checkpoint_path.stat().st_size != manifest.get("size_bytes"):
            return None, "checkpoint_size_mismatch"
        if self._sha256(checkpoint_path) != manifest.get("sha256"):
            return None, "checkpoint_digest_mismatch"

        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=True,
            )
        except (OSError, RuntimeError, ValueError):
            return None, "checkpoint_load_failed"
        if not isinstance(checkpoint, dict):
            return None, "checkpoint_invalid"
        for key, value in expected.items():
            if checkpoint.get(key) != value:
                return None, f"checkpoint_{key}_mismatch"
        if checkpoint.get("completed_epoch") != manifest.get(
            "completed_epoch"
        ):
            return None, "checkpoint_epoch_mismatch"
        return checkpoint, "restored"

    def clear(self) -> None:
        try:
            manifest = json.loads(
                self.manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            manifest = {}
        checkpoint_file = (
            manifest.get("checkpoint_file")
            if isinstance(manifest, dict)
            else None
        )
        if isinstance(checkpoint_file, str):
            candidate = self.root / checkpoint_file
            if candidate.parent == self.root:
                try:
                    candidate.unlink()
                except FileNotFoundError:
                    pass
        try:
            self.manifest_path.unlink()
        except FileNotFoundError:
            pass
