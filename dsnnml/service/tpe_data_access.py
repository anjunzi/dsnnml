"""Operator-owned local directory policy; not user identity or a file lease."""

import re
from pathlib import Path
from urllib.parse import unquote, urlparse

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.cnn_search_evidence import _regular_file


class TPEDataAccessDenied(ValueError):
    """Public data policy rejected the source; raw paths stay server-side."""


def authorize_order_data(order, roots):
    try:
        bindings = order["data_bindings"]
        if not isinstance(bindings, dict) or len(bindings) != 1:
            raise ValueError("TPE requires exactly one training data binding")
        return authorize_training_data(next(iter(bindings.values())), roots)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise TPEDataAccessDenied("TPE data source not authorized by operator policy") from exc


def _local_absolute(value):
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("TPE data path must be an absolute local path")
    if re.match(r"^[A-Za-z]:[\\/]", value):
        raw = value
    else:
        parsed = urlparse(value)
        if parsed.scheme not in ("", "file") or parsed.netloc:
            raise ValueError("TPE data access rejects remote and network paths")
        raw = unquote(parsed.path) if parsed.scheme == "file" else value
        if re.match(r"^/[A-Za-z]:/", raw):
            raw = raw[1:]
    path = Path(raw)
    if (raw.startswith(("\\\\", "//")) or not path.is_absolute() or ".." in path.parts
            or any(":" in part for part in path.parts[1:])):
        raise ValueError("TPE data access rejects relative, traversing and stream paths")
    return path


def normalize_data_roots(roots):
    """Freeze operator-supplied directories; empty means access is disabled."""
    if not isinstance(roots, (tuple, list)) or len(roots) > 16:
        raise ValueError("TPE data access requires at most 16 operator directories")
    normalized = []
    for value in roots:
        path = _local_absolute(str(value) if isinstance(value, Path) else value)
        if path == Path(path.anchor) or path.resolve(strict=True) != path or not path.is_dir():
            raise ValueError("TPE data root must be an existing unredirected non-volume directory")
        if str(path) not in normalized:
            normalized.append(str(path))
    return tuple(normalized)


def authorize_training_data(artifact, roots):
    """Check before opening bytes; callers recheck in the actual reader process.

    Directories must remain operator-controlled. Checks do not lock paths or
    defeat concurrent privileged filesystem replacement; this is not a sandbox.
    """
    allowed = normalize_data_roots(roots)
    if not allowed:
        raise ValueError("TPE public data observation is disabled without operator directories")
    ref = ArtifactRef.from_value(artifact)
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", ref.checksum):
        raise ValueError("TPE public data observation requires a canonical checksum")
    path = _local_absolute(ref.uri)
    if path.suffix.lower() != ".npz" or not any(Path(root) in path.parents for root in allowed):
        raise ValueError("TPE training data is outside approved local NPZ directories")
    # No content/checksum read here. The bounded data observer verifies bytes.
    _regular_file(path)
    return path
