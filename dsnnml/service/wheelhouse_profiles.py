"""Trusted optional-profile names and lock locations (standard library only)."""

import re
from pathlib import Path

PROFILE_LOCKS = {"grpc": "requirements-grpc-py38.lock",
                 "fmu": "requirements-fmu-py38.lock",
                 "optuna": "requirements-optuna-py38.lock",
                 "s3": "requirements-s3-py38.lock"}


def manifest_version(selected):
    """Keep established contracts unchanged; explicit S3 requires its own version."""
    return "3.2" if "s3" in selected else ("3.1" if selected else "3.0")


def profile_locks(lock_file, features=()):
    """Return canonical selection and fixed sibling locks, never arbitrary paths."""
    if not isinstance(features, (list, tuple)) or any(
            not isinstance(value, str) or value not in PROFILE_LOCKS for value in features):
        raise ValueError("wheelhouse features must be a list of supported profile names")
    if len(features) != len(set(features)):
        raise ValueError("wheelhouse features must not contain duplicates")
    if "s3" in features and "fmu" in features:
        raise ValueError("combined S3/FMU offline profile is not approved")
    selected = sorted(features)
    paths = [Path(lock_file).with_name(PROFILE_LOCKS[name]) for name in selected]
    for path in paths:
        if path.is_symlink() or not path.is_file():
            raise ValueError("feature lock must be a regular non-symlink file: " + path.name)
    return selected, paths


def read_exact_pins(path):
    """Strict stdlib lock reader for pre-install profile verification."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("profile input must be a regular non-symlink file: " + path.name)
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==([A-Za-z0-9.!+_-]+)", line)
        if not match:
            raise ValueError("profile lock requires exact pins")
        name = re.sub(r"[-_.]+", "-", match[1]).lower()
        if name in pins:
            raise ValueError("profile lock contains duplicate distribution: " + name)
        pins[name] = match[2]
    if not pins:
        raise ValueError("profile lock contains no requirements")
    return pins


def extend_with_profiles(base, locks):
    expected = dict(base)
    for path in locks:
        additions = read_exact_pins(path)
        overlaps = sorted(set(expected) & set(additions))
        if overlaps:
            raise ValueError("feature lock must not replace or duplicate distributions: " + ", ".join(overlaps))
        expected.update(additions)
    return expected
