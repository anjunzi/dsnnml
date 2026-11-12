"""Frozen test inputs without an importable source algorithm package.

This is a local verification helper for trusted repository fixtures, not an
execution sandbox for untrusted Python. Never copy dsnnml into the fixture root.
"""

import hashlib
import json
from pathlib import Path

DIRECTORIES = ("tests", "contracts", "examples", "sample_data", "configs")
IGNORED = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def _root(path):
    path = Path(path).absolute()
    if path.is_symlink() or path.resolve() != path:
        raise ValueError("fixture root must not be redirected")
    return path


def _inventory(root, *, isolated=False):
    root = _root(root)
    if isolated:
        extra = {p.name for p in root.iterdir()} - set(DIRECTORIES) - {"pyproject.toml"} - IGNORED
        if extra:
            raise ValueError("unexpected isolated fixture root entries: " + str(sorted(extra)))
    paths = [root / "pyproject.toml"]
    for name in DIRECTORIES:
        directory = root / name
        if not directory.is_dir():
            raise ValueError("missing fixture directory: " + name)
        paths.append(directory)
        paths.extend(directory.rglob("*"))
    entries = []
    for path in sorted(paths, key=lambda item: item.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if IGNORED.intersection(relative.parts) or path.suffix in {".pyc", ".pyo"}:
            continue
        if path.is_symlink() or root not in path.resolve().parents:
            raise ValueError("fixture input must not be redirected: " + str(relative))
        if path.is_dir():
            continue
        raw = path.read_bytes()
        entries.append(dict(path=relative.as_posix(), size=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
    return entries


def _manifest(entries):
    raw = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return dict(schema_version=1, files=entries, sha256=hashlib.sha256(raw).hexdigest())


def stage_fixtures(source, target):
    """Create a fresh, byte-bound copy of test/contract/sample inputs only."""
    source, target = _root(source), _root(target)
    if (target == source or target.exists() or
            any(target == source / name or source / name in target.parents for name in DIRECTORIES)):
        raise ValueError("fresh fixture target outside source input directories required")
    manifest = _manifest(_inventory(source))
    target.mkdir(parents=True, exist_ok=False)
    for name in DIRECTORIES:
        (target / name).mkdir()
    for entry in manifest["files"]:
        path = target / entry["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write((source / entry["path"]).read_bytes())
    return verify_fixtures(source, target, manifest)


def verify_fixtures(source, target, manifest):
    """Re-inventory both sides; changed, missing and added inputs all fail."""
    if _manifest(_inventory(source)) != manifest or _manifest(_inventory(target, isolated=True)) != manifest:
        raise ValueError("source or isolated fixture identity changed")
    return manifest
