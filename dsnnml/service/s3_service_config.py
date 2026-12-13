"""Digest-pinned maintainer configuration; no credentials or implicit downloads."""

from __future__ import annotations

import hashlib
import json
import re
import typing as _typing
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from dsnnml._paths import is_reparse_point
from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.s3_artifact_store import (
    S3ArtifactStoreError,
    S3RemoteArtifactStore,
    S3StorageProfile,
    object_uri,
)
from dsnnml.service.s3_dataset_materializer import S3DatasetMaterializer
from dsnnml.service.s3_production_inputs import S3ProductionInputs

MAX_CONFIG_BYTES = 256 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024


class S3ConfigurationError(ValueError):
    """Sanitized operator error; never print parsed values or credentials."""


def _unique_object(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError("duplicate JSON key")
        result[name] = value
    return result


def _finite_constant(_):
    raise ValueError("non-finite JSON")


@dataclass(frozen=True)
class S3ServiceConfig:
    sha256: str
    profile: S3StorageProfile
    cache_root: Path
    sources: _typing.Tuple[_typing.Tuple[ArtifactRef, int], ...]
    max_cache_bytes: int = 0

    @contextmanager
    def open_inputs(self, *, access_key, secret_key, session_token=None, prepare=False):
        """Keep one client alive through app shutdown; check is read-only.

        prepare=True is an explicit operator action. Even then corrupted existing
        entries are refused, not repaired. Successfully prepared earlier entries
        remain after a later failure; this is not an all-files transaction.
        """
        if type(prepare) is not bool:
            raise S3ConfigurationError("prepare must be an explicit boolean")
        store = None
        try:
            store = S3RemoteArtifactStore.connect(self.profile, access_key=access_key,
                                                 secret_key=secret_key, session_token=session_token)
            materializer = S3DatasetMaterializer(self.cache_root, store=store)
            inputs = S3ProductionInputs(materializer, approved_sources=self.sources,
                                        max_cache_bytes=self.max_cache_bytes)
            for source, size in self.sources:
                materializer.materialize(source, size_bytes=size, reuse_only=not prepare)
        except Exception:
            if store is not None:
                store.close()
            raise S3ConfigurationError("S3 configuration or prepared input validation failed; no fallback allowed") from None
        try:
            yield inputs
        finally:
            store.close()


def load_s3_config(path, *, sha256):
    """Read one bounded, exact-byte-approved configuration; never connect/write."""
    try:
        if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise ValueError
        with Path(path).open("rb") as stream:
            payload = stream.read(MAX_CONFIG_BYTES + 1)
        if len(payload) > MAX_CONFIG_BYTES or hashlib.sha256(payload).hexdigest() != sha256:
            raise ValueError
        raw = json.loads(payload.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_finite_constant)
        if not isinstance(raw, dict):
            raise ValueError
        dynamic = raw.get("schema_version") == "s3-production-service-v2"
        fields = {"schema_version", "profile", "cache_root", "approved_sources"}
        if dynamic:
            fields.add("max_cache_bytes")
        if set(raw) != fields or (not dynamic and raw["schema_version"] != "s3-production-service-v1"):
            raise ValueError
        profile_raw = dict(raw["profile"])
        for name in ("read_prefixes", "write_prefixes"):
            value = profile_raw.get(name, [])
            if not isinstance(value, list):
                raise ValueError
            profile_raw[name] = tuple(value)
        profile = S3StorageProfile(**profile_raw)
        if not profile.read_prefixes or profile.write_prefixes:
            raise ValueError("input configuration must have explicit read-only scope")
        if profile.ca_bundle is not None and not Path(profile.ca_bundle).is_absolute():
            raise ValueError
        root = Path(raw["cache_root"])
        if (not root.is_absolute() or root == Path(root.anchor) or ".." in root.parts
                or any(p.is_symlink() or is_reparse_point(p) for p in (root, *root.parents))
                or (root.exists() and not root.is_dir())):
            raise ValueError
        entries = raw["approved_sources"]
        if dynamic:
            limit = raw["max_cache_bytes"]
            if entries != [] or type(limit) is not int or not 0 < limit <= 2**63 - 1:
                raise ValueError
            return S3ServiceConfig(sha256, profile, root, (), limit)
        if not isinstance(entries, list) or not 1 <= len(entries) <= 32:
            raise ValueError
        sources = []
        for entry in entries:
            if not isinstance(entry, dict) or set(entry) != {"artifact", "size_bytes"}:
                raise ValueError
            source = ArtifactRef.from_value(entry["artifact"])
            if (not source.version.strip() or not re.fullmatch(r"sha256:[0-9a-f]{64}", source.checksum)):
                raise ValueError
            parsed = urlsplit(source.uri)
            query = parse_qs(parsed.query, keep_blank_values=True, strict_parsing=True)
            key = unquote(parsed.path[1:], errors="strict")
            if (parsed.netloc != profile.bucket or set(query) != {"versionId"} or len(query["versionId"]) != 1
                    or len(key.encode("utf-8")) > 1024 or any(ord(c) < 32 or ord(c) == 127 for c in key)
                    or not any(key.startswith(prefix) for prefix in profile.read_prefixes)
                    or source.uri != object_uri(profile.bucket, key, query["versionId"][0])):
                raise ValueError
            sources.append((source, entry["size_bytes"]))
        # Reuse existing approval checks without building an SDK client.
        S3ProductionInputs(S3DatasetMaterializer(root, store=S3RemoteArtifactStore(profile, client=None)),
                           approved_sources=sources)
        if sum(size for _, size in sources) > MAX_TOTAL_BYTES:
            raise ValueError
        return S3ServiceConfig(sha256=sha256, profile=profile, cache_root=root, sources=tuple(sources))
    except (OSError, TypeError, ValueError, KeyError, RecursionError, S3ArtifactStoreError):
        raise S3ConfigurationError("Invalid or unapproved S3 configuration; expected pinned read-only service config") from None
