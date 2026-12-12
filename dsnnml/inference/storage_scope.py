"""Refuse independent inference access to opt-in maintenance task stores.

This is a cooperating entry-point check, not an OS lease or protection against
host administrators, bind aliases, hard links or concurrent directory changes.
No record is created or repaired, and no maintenance permission is granted.
"""
import json
import re
import stat
from pathlib import Path

MESSAGE = "维护任务卷或不可核验目录不能用于未登记推理；请使用独立交付副本及专用目录。"


class ManagedStorageError(ValueError):
    pass


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ManagedStorageError(MESSAGE)
        result[key] = value
    return result


def require_independent_path(path, *, enrolled_root=None):
    """Check both lexical and resolved ancestors, without reading model bytes.

Only valid legacy enrollment markers without the new maintenance contract keep
their prior behavior. Unknown/damaged enrollment records fail closed.
An internal caller may exempt exactly its live-attested enrollment root, never
an HTTP-supplied root. Nested or other enrollment markers remain checked.
"""
    try:
        original = Path(path).absolute()
        resolved = original.resolve()
        checked = set()
        for location in (original, resolved):
            if len(location.parents) > 128:
                raise ManagedStorageError(MESSAGE)
            for directory in (location, *location.parents):
                if directory in checked:
                    continue
                checked.add(directory)
                if enrolled_root is not None and directory == Path(enrolled_root).absolute():
                    continue
                marker = directory / ".maintainer-store.json"
                try:
                    before = marker.lstat()
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if not stat.S_ISREG(before.st_mode) or before.st_size > 4096:
                    raise ManagedStorageError(MESSAGE)
                with marker.open("rb") as stream:
                    raw = stream.read(4097)
                after = marker.lstat()
                # Reading can legitimately update atime. Compare identity and
                # mutation metadata, never make read access invalidate itself.
                fields = ("st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns", "st_ctime_ns")
                if len(raw) > 4096 or any(getattr(before, key) != getattr(after, key) for key in fields):
                    raise ManagedStorageError(MESSAGE)
                value = json.loads(raw, object_pairs_hook=_pairs)
                if (type(value) is not dict
                        or set(value) != {"contract", "store_id", "public_key_sha256"}
                        or value["contract"] != "maintainer-planned-store-v1"
                        or type(value["store_id"]) is not str or not re.fullmatch(r"[0-9a-f]{32}", value["store_id"])
                        or type(value["public_key_sha256"]) is not str
                        or not re.fullmatch(r"[0-9a-f]{64}", value["public_key_sha256"])):
                    # Opt-in maintenance_contract, unknown versions and broken
                    # markers all refuse; never assume a missing flag is safe.
                    raise ManagedStorageError(MESSAGE)
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        raise ManagedStorageError(MESSAGE) from exc
