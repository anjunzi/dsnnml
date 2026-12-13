"""Private, persistent S3 dataset copies; not an HTTP or recovery permission.

Only trusted service construction supplies the store and a dedicated private
root. Callers must authorize the user separately and keep this root inaccessible
to other writers. Original references are never replaced in order snapshots.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import typing as _typing
from dataclasses import dataclass, replace
from pathlib import Path

from dsnnml._paths import is_reparse_point
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.s3_artifact_store import S3ArtifactStoreError, S3RemoteArtifactStore


def _raise_walk_error(error):
    raise error


def _require_plain_path(path: Path) -> None:
    from dsnnml.inference.storage_scope import ManagedStorageError, require_independent_path

    try:
        require_independent_path(path)
    except ManagedStorageError as exc:
        raise S3ArtifactStoreError("S3副本须使用独立目录；维护任务卷或不可核验目录禁止读写。") from exc
    for item in (path, *path.parents):
        if item.is_symlink() or is_reparse_point(item):
            raise S3ArtifactStoreError("S3 materialization refuses linked paths")


@dataclass(frozen=True)
class MaterializedS3Dataset:
    source: ArtifactRef
    local: ArtifactRef
    mapping_path: Path


class S3DatasetMaterializer:
    """Materialize or reverify one fixed dataset, never repair a bad cache.

    Entries are visible only after directory rename. A process interrupted
    before commit may leave its own .pending-* directory; it is not reusable
    and is not automatically swept. This is not a Run/SQLite transaction.
    """

    def __init__(self, root: _typing.Union[str, Path], *, store: S3RemoteArtifactStore):
        self.root = Path(root).absolute()
        self.store = store

    def materialize(
        self, source: ArtifactRef, *, size_bytes: int,
        cancel_check: _typing.Union[_typing.Callable[[], None], None] = None,
        reuse_only: bool = False,
        max_cache_bytes: int = 0,
        preview=None,
    ) -> MaterializedS3Dataset:
        source.validate()
        if (source.kind != "dataset" or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", source.format)
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", source.checksum)):
            raise S3ArtifactStoreError("S3 dataset requires a format and canonical SHA-256")
        if type(size_bytes) is not int or not 0 < size_bytes <= self.store.profile.max_object_bytes:
            raise S3ArtifactStoreError("S3 dataset size is invalid or exceeds profile limit")
        identity = {
            "schema_version": "s3-dataset-materialization-v1",
            "storage_profile": self.store.profile.name,
            "endpoint_url": self.store.profile.endpoint_url.rstrip("/"),
            "region": self.store.profile.region,
            "source": source.to_dict(), "size_bytes": size_bytes,
        }
        try:
            encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError, OverflowError, RecursionError):
            raise S3ArtifactStoreError("S3 dataset identity must be finite JSON") from None
        if len(encoded) > 65536:
            raise S3ArtifactStoreError("S3 dataset identity exceeds 64 KiB")
        # Snapshot mutable metadata so the result does not share caller state.
        source = ArtifactRef.from_value(json.loads(encoded)["source"])
        key = hashlib.sha256(encoded).hexdigest()
        entry = self.root / key
        payload_name = "payload." + source.format
        expected = json.dumps({**json.loads(encoded), "payload": payload_name},
                              ensure_ascii=False, sort_keys=True,
                              separators=(",", ":"), allow_nan=False).encode("utf-8")
        if cancel_check:
            cancel_check()
        _require_plain_path(entry)
        if preview is not None and not entry.exists():
            entry = preview.directory(self.root) / key
        if reuse_only:
            if not entry.exists():
                raise S3ArtifactStoreError("S3 dataset copy is not prepared; no download authorized")
            return self._read_entry(entry, expected, source, size_bytes, cancel_check)
        self.root.mkdir(parents=True, exist_ok=True)
        if entry.exists():
            return self._read_entry(entry, expected, source, size_bytes, cancel_check)
        if max_cache_bytes:
            # Account for incomplete downloads too. Never evict recovery evidence.
            required = size_bytes + len(expected)
            if required > max_cache_bytes or shutil.disk_usage(self.root).free < required:
                raise S3ArtifactStoreError("S3 staging space unavailable")
            for directory, children, files in os.walk(self.root, onerror=_raise_walk_error):
                for name in children:
                    child = Path(directory) / name
                    if child.is_symlink() or is_reparse_point(child):
                        raise S3ArtifactStoreError("linked S3 cache directory")
                for name in files:
                    required += (Path(directory) / name).lstat().st_size
                    if required > max_cache_bytes:
                        raise S3ArtifactStoreError("S3 cache quota exhausted")
        temporary = Path(tempfile.mkdtemp(prefix=".pending-", dir=self.root))
        try:
            self.store.download_file(source.uri, temporary / payload_name,
                                     checksum=source.checksum, size_bytes=size_bytes,
                                     cancel_check=cancel_check)
            with (temporary / "mapping.json").open("xb") as output:
                output.write(expected)
                output.flush()
                os.fsync(output.fileno())
            if cancel_check:
                cancel_check()
            try:
                # Completed entries are nonempty; rename cannot overwrite one.
                temporary.rename(entry)
            except OSError:
                if not entry.exists():
                    raise
            return self._read_entry(entry, expected, source, size_bytes, cancel_check)
        finally:
            # Only this call's freshly allocated, confined staging directory.
            if temporary.exists() and temporary.parent == self.root:
                shutil.rmtree(temporary)

    def _read_entry(self, entry, expected, source, size_bytes, cancel_check):
        manifest = entry / "mapping.json"
        payload = entry / ("payload." + source.format)
        _require_plain_path(manifest)
        _require_plain_path(payload)
        if (not manifest.is_file() or manifest.stat().st_size != len(expected)
                or manifest.read_bytes() != expected or not payload.is_file()
                or payload.stat().st_size != size_bytes):
            raise S3ArtifactStoreError("S3 materialization identity or size differs; retained for inspection")
        digest = hashlib.sha256()
        with payload.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                if cancel_check:
                    cancel_check()
                digest.update(chunk)
        if "sha256:" + digest.hexdigest() != source.checksum:
            raise S3ArtifactStoreError("S3 materialization checksum differs; retained for inspection")
        # Recheck current profile AND server GetObjectVersion permission, even
        # on cache hits. A previous download is not an enduring access grant.
        if cancel_check:
            cancel_check()
        with self.store.open_reader(source.uri) as reader:
            if reader.length != size_bytes:
                raise S3ArtifactStoreError("S3 materialization remote size differs")
        return MaterializedS3Dataset(
            source=source, local=replace(source, uri=payload.as_uri()), mapping_path=manifest,
        )
