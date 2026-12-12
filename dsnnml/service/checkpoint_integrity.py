"""Read-only checkpoint file checks; no training imports, directories or index writes."""

from __future__ import annotations

import hashlib
import json
import re

from dsnnml._paths import io_path, plain_path

MANIFEST_LIMIT = 64 * 1024


def checkpoint_identity(component, node_id, execution_fingerprint):
    stem = hashlib.sha256(f"{component}\0{node_id}".encode()).hexdigest()[:20]
    expected = {"schema_version": "1.0", "kind": "in_progress_training",
                "component": component, "node_id": node_id,
                "execution_fingerprint": execution_fingerprint}
    return stem, expected


def read_manifest(path, *, read_guard=None):
    """Bound metadata reads and reject symlink/junction redirection."""
    try:
        path = io_path(path)
        if read_guard is not None:
            read_guard(plain_path(path))
        if plain_path(path.resolve(strict=True)) != plain_path(path):
            return None, "manifest_external"
        if not path.is_file():
            return None, "manifest_unreadable"
        if path.stat().st_size > MANIFEST_LIMIT:
            return None, "manifest_too_large"
        with path.open("rb") as stream:
            raw = stream.read(MANIFEST_LIMIT + 1)
        if read_guard is not None:
            read_guard(plain_path(path))
        if len(raw) > MANIFEST_LIMIT:
            return None, "manifest_too_large"
        value = json.loads(raw.decode("utf-8"))
    except FileNotFoundError:
        return None, "manifest_not_found"
    except (OSError, ValueError, RuntimeError, UnicodeDecodeError):
        return None, "manifest_unreadable"
    return (value, "read") if isinstance(value, dict) else (None, "manifest_invalid")


def inspect_checkpoint(source_root, component, node_id, execution_fingerprint, *, consume=None, read_guard=None):
    """Verify identity, generation and digest. Optional consume(bytes) limits preview IO.

    A passed result is an observation, not a snapshot or a payload/restore guarantee.
    Runtime callers must still validate the restricted-loaded payload and model state.
    """
    if source_root is None:
        return None, None, "not_requested"
    try:
        source = io_path(source_root)
        if read_guard is not None:
            read_guard(plain_path(source))
        if plain_path(source.resolve(strict=True)) != plain_path(source) or not source.is_dir():
            return None, None, "source_missing"
    except (OSError, ValueError, RuntimeError):
        return None, None, "source_missing"
    stem, expected = checkpoint_identity(component, node_id, execution_fingerprint)
    manifest, status = read_manifest(source / f"{stem}-resume.json", read_guard=read_guard)
    if manifest is None:
        return None, None, status
    for key, value in expected.items():
        if manifest.get(key) != value:
            return None, manifest, f"{key}_mismatch"
    name = manifest.get("checkpoint_file")
    if not isinstance(name, str) or not re.fullmatch(rf"{stem}-[0-9a-f]{{32}}\.pt", name):
        return None, manifest, "checkpoint_name_invalid"
    path = source / name
    try:
        if read_guard is not None:
            read_guard(plain_path(path))
        if plain_path(path.resolve(strict=True)) != plain_path(path) or not path.is_file():
            return None, manifest, "checkpoint_missing_or_external"
        size = manifest.get("size_bytes")
        if type(size) is not int or size <= 0 or path.stat().st_size != size:
            return None, manifest, "checkpoint_size_mismatch"
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            while True:
                amount = min(1024 * 1024, size - count + 1)
                if consume is not None:
                    consume(amount)
                chunk = stream.read(amount)
                if not chunk:
                    break
                count += len(chunk)
                if count > size:
                    return None, manifest, "checkpoint_size_mismatch"
                digest.update(chunk)
        if read_guard is not None:
            read_guard(plain_path(path))
        if consume is not None:
            consume(0)
        if count != size:
            return None, manifest, "checkpoint_size_mismatch"
        if digest.hexdigest() != manifest.get("sha256"):
            return None, manifest, "checkpoint_digest_mismatch"
    except (OSError, ValueError, RuntimeError):
        return None, manifest, "checkpoint_unreadable"
    return plain_path(path), manifest, "files_verified"
