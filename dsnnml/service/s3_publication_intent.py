"""Byte-pinned local publication intent, not a Run or recovery permission.

The trusted caller selects accepted ONNX/card files from the authoritative Run.
This module never discovers files, loads a model, connects S3 or changes a Run.
Persistence, publisher stop proof and source authentication belong to the owner.
"""

import hashlib
import json
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path

from dsnnml._paths import is_reparse_point
from dsnnml.service.s3_publication_config import S3PublicationConfig

MANIFEST_BUDGET_BYTES = 32 * 1024
MAX_INTENT_BYTES = 64 * 1024


class S3PublicationIntentError(ValueError):
    """Sanitized contract rejection; preserve source files and old evidence."""


@dataclass(frozen=True)
class S3PublicationIntent:
    payload: bytes

    @property
    def checksum(self):
        return "sha256:" + hashlib.sha256(self.payload).hexdigest()

    @property
    def state_contract(self):
        """Version projection only; callers must still authenticate the intent."""
        try:
            version = json.loads(self.payload)["schema_version"]
            return {"s3-publication-intent-v1": "s3-run-publication-v1",
                    "s3-publication-intent-v2": "s3-run-publication-v2",
                    "s3-publication-intent-v3": "s3-run-publication-v3",
                    "s3-publication-intent-v4": "s3-run-publication-v4",
                    "s3-publication-intent-v5": "s3-run-publication-v5",
                    "s3-publication-intent-v6": "s3-run-publication-v6",
                    "s3-publication-intent-v7": "s3-run-publication-v7",
                    "s3-publication-intent-v8": "s3-run-publication-v8"}[version]
        except (ValueError, KeyError, TypeError):
            raise S3PublicationIntentError("unknown publication intent version") from None


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def _plain(path):
    if any(p.is_symlink() or is_reparse_point(p) for p in (path, *path.parents)):
        raise ValueError("linked source")
    return path.stat()


def _identity(config, source_root, source_run_id, order_id, order_checksum):
    if (type(config) is not S3PublicationConfig
            or re.fullmatch(r"[0-9a-f]{64}", config.sha256) is None
            or any(not isinstance(v, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", v) is None
                   for v in (source_run_id, order_id))
            or not isinstance(order_checksum, str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", order_checksum) is None):
        raise ValueError("invalid identity")
    root = Path(source_root)
    if (root.as_posix().startswith("//") or not root.is_absolute()
            or ".." in root.parts or not stat.S_ISDIR(_plain(root).st_mode)):
        raise ValueError("invalid source root")
    root = root.resolve(strict=True)
    profile_digest = hashlib.sha256(_canonical(asdict(config.profile))).hexdigest()
    version = config.contract_version
    return root, dict(schema_version="s3-publication-intent-" + version, source_run_id=source_run_id,
                      order_id=order_id, order_checksum=order_checksum,
                      source_root=root.as_posix(), config_sha256=config.sha256,
                      profile_sha256=profile_digest, **config.target_identity, format="onnx",
                      manifest_budget_bytes=MANIFEST_BUDGET_BYTES)


def _observe(root, relative, limit):
    # Portable paths only. No Windows drive, alternate stream, UNC or dot segment.
    if (not isinstance(relative, str) or not relative or len(relative) > 1024
            or any(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,254}", p) is None
                   or p in (".", "..") for p in relative.split("/"))):
        raise ValueError("invalid relative path")
    path = root.joinpath(*relative.split("/"))
    before = _plain(path)
    if not stat.S_ISREG(before.st_mode) or not 0 < before.st_size <= limit:
        raise ValueError("invalid source file")
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with os.fdopen(os.open(str(path), flags), "rb") as stream:
        opened = os.fstat(stream.fileno())
        if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
            raise ValueError("source replaced before reading")
        digest, size = hashlib.sha256(), 0
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            size += len(chunk)
            if size > limit:
                raise ValueError("source exceeds budget")
            digest.update(chunk)
        after = _plain(path)
        if ((before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)
                != (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns)
                or size != before.st_size):
            raise ValueError("source changed during reading")
    return dict(path=relative, size_bytes=size, checksum="sha256:" + digest.hexdigest())


def freeze_publication_intent(*, config, source_root, source_run_id, order_id, order_checksum, files):
    """Pin exactly the configured source roles, with manifest headroom.

    The record is internal, host-local and NOT authenticated by its own digest.
    The owner must persist it atomically with the authoritative source Run before
    any upload. A model extension here is not an ONNX semantic validation.
    """
    try:
        root, record = _identity(config, source_root, source_run_id, order_id, order_checksum)
        if type(files) is not dict or set(files) != set(config.roles) - {"manifest"}:
            raise ValueError("exact configured source roles required")
        if any(not isinstance(path, str) or not path.endswith(".onnx" if role == "model" else ".json")
               for role, path in files.items()):
            raise ValueError("invalid role extension")
        objects = {role: _observe(root, files[role], config.profile.max_object_bytes)
                   for role in sorted(files)}
        total = sum(entry["size_bytes"] for entry in objects.values())
        if (MANIFEST_BUDGET_BYTES > config.profile.max_object_bytes
                or total + MANIFEST_BUDGET_BYTES > config.profile.max_publication_bytes):
            raise ValueError("publication including manifest exceeds budget")
        record.update(objects=objects, total_source_bytes=total)
        payload = _canonical(record)
        if len(payload) > MAX_INTENT_BYTES:
            raise ValueError("oversized intent")
        return S3PublicationIntent(payload)
    except (OSError, ValueError, TypeError, AttributeError):
        raise S3PublicationIntentError("S3 publication intent rejected; preserve source artifacts") from None


def load_publication_intent(payload, *, checksum, config, source_root, source_run_id, order_id, order_checksum):
    """Recheck original canonical bytes against owner-held identity and files.

    ``checksum`` and source identity must come from the trusted Run transaction,
    never the candidate record itself. Rechecking does not authorize execution.
    """
    try:
        if (type(payload) is not bytes or not 0 < len(payload) <= MAX_INTENT_BYTES
                or not isinstance(checksum, str)
                or re.fullmatch(r"sha256:[0-9a-f]{64}", checksum) is None
                or S3PublicationIntent(payload).checksum != checksum):
            raise ValueError("invalid intent bytes")
        raw = json.loads(payload.decode("utf-8"))
        # Canonical equality below rejects duplicate keys, unknown fields, NaN,
        # whitespace variants and changed claimed sizes/identities. Do not repair.
        if type(raw) is not dict or type(raw.get("objects")) is not dict:
            raise ValueError("invalid intent record")
        files = {role: entry["path"] for role, entry in raw["objects"].items()}
        observed = freeze_publication_intent(
            config=config, source_root=source_root, source_run_id=source_run_id,
            order_id=order_id, order_checksum=order_checksum, files=files,
        )
        if observed.payload != payload:
            raise ValueError("intent no longer matches authoritative source")
        return observed
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RecursionError):
        raise S3PublicationIntentError("S3 publication intent recheck failed; preserve source artifacts") from None
