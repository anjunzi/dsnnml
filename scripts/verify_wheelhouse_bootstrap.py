"""Standard-library-only integrity gate run before executing wheel contents."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import runpy
import sys
import typing as _typing
from pathlib import Path
from typing import Any, Mapping, Sequence

_SHA256 = re.compile(r"^sha256:[0-9a-f]{64}$")
_MANIFEST_KEYS = {
    "schema_version",
    "generated_at",
    "complete",
    "target",
    "inputs",
    "file_count",
    "aggregate_sha256",
    "files",
}
_FILE_KEYS = {"distribution", "version", "filename", "size_bytes", "sha256"}
_TARGET_KEYS = {"implementation", "python_version", "python_abi", "system", "machine"}
_INPUT_KEYS = {"runtime_lock", "build_tools", "pytorch"}
_RUNTIME_LOCK_KEYS = {"logical_path", "sha256"}
_BUILD_TOOLS = ["pip==25.0.1", "setuptools==75.3.2", "wheel==0.45.1"]

# Load only this trusted source file, not dsnnml.__init__ (which imports Torch).
# No code is loaded from the unverified wheelhouse or lock directory.
_profiles = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                              "dsnnml/service/wheelhouse_profiles.py"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def verify_bootstrap(
    *,
    wheelhouse_dir: Path,
    manifest_path: Path,
    lock_file: Path,
    expected_manifest_sha256: str,
    features: Sequence[str] = (),
) -> _typing.Dict[str, Any]:
    """Verify the closed file set and hashes without importing third-party code."""
    _require_target_runtime()
    if not _SHA256.fullmatch(expected_manifest_sha256):
        raise ValueError("expected manifest SHA-256 must use sha256:<64 lowercase hex>")
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("wheelhouse manifest must be a regular non-symlink file")
    if file_sha256(manifest_path) != expected_manifest_sha256:
        raise ValueError("wheelhouse manifest SHA-256 does not match reviewed value")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or set(payload) != _MANIFEST_KEYS:
        raise ValueError("wheelhouse manifest contains unknown or missing fields")
    selected, locks = _profiles["profile_locks"](lock_file, features)
    version = _profiles["manifest_version"](selected)
    if payload.get("schema_version") != version or payload.get("complete") is not True:
        raise ValueError("wheelhouse manifest is not complete or does not match selected profiles")
    _require_target(payload.get("target"))
    inputs = payload.get("inputs")
    expected = None
    if selected:
        if not isinstance(inputs, dict) or set(inputs) != _INPUT_KEYS | {"features", "feature_locks"}:
            raise ValueError("profile inputs contain unknown or missing fields")
        bound_locks = [{"logical_path": "deployment/docker/" + path.name,
                        "sha256": file_sha256(path)} for path in locks]
        if inputs["features"] != selected or inputs["feature_locks"] != bound_locks:
            raise ValueError("profile selection or lock SHA-256 mismatch")
        base = _profiles["read_exact_pins"](lock_file)
        if len(base) != 43:
            raise ValueError("profile base must contain 43 runtime pins")
        for pin in _BUILD_TOOLS + ["torch==2.4.1+cpu"]:
            name, pinned = pin.split("==")
            if name in base:
                raise ValueError("profile base duplicates build tool or torch")
            base[name] = pinned
        expected = _profiles["extend_with_profiles"](base, locks)
        inputs = {key: inputs[key] for key in _INPUT_KEYS}
    _require_lock(inputs, lock_file)

    files = payload.get("files")
    count = len(expected) if expected is not None else 47
    if not isinstance(files, list) or payload.get("file_count") != count or len(files) != count:
        raise ValueError(f"wheelhouse manifest must contain exactly {count} files")
    expected_entries = {manifest_path.name}
    names = set()
    distributions = set()
    aggregate = hashlib.sha256()
    for item in files:
        if not isinstance(item, dict) or set(item) != _FILE_KEYS:
            raise ValueError("wheelhouse file record contains unknown or missing fields")
        filename = item.get("filename")
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.endswith(".whl")
        ):
            raise ValueError("wheelhouse filename must be a basename ending in .whl")
        distribution = item.get("distribution")
        version = item.get("version")
        if not isinstance(distribution, str) or not distribution:
            raise ValueError("wheelhouse distribution must be non-empty")
        if not isinstance(version, str) or not version:
            raise ValueError("wheelhouse version must be non-empty")
        if expected is not None and expected.get(distribution) != version:
            raise ValueError("wheelhouse distribution/version does not match profile locks")
        if filename in names or distribution in distributions:
            raise ValueError("wheelhouse filenames and distributions must be unique")
        names.add(filename)
        distributions.add(distribution)
        expected_entries.add(filename)

        path = wheelhouse_dir / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"wheel must be a regular non-symlink file: {filename}")
        size = item.get("size_bytes")
        digest = item.get("sha256")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"wheel size is invalid: {filename}")
        if path.stat().st_size != size or not isinstance(digest, str):
            raise ValueError(f"wheel size or SHA-256 metadata is invalid: {filename}")
        if not _SHA256.fullmatch(digest) or file_sha256(path) != digest:
            raise ValueError(f"wheel SHA-256 mismatch: {filename}")
        aggregate.update(f"{digest}  {filename}\n".encode())

    actual_entries = {path.name for path in wheelhouse_dir.iterdir()}
    if actual_entries != expected_entries:
        raise ValueError("wheelhouse directory contains missing or unexpected entries")
    calculated = f"sha256:{aggregate.hexdigest()}"
    if payload.get("aggregate_sha256") != calculated:
        raise ValueError("wheelhouse aggregate SHA-256 mismatch")
    return payload


def _require_target_runtime() -> None:
    if platform.python_implementation() != "CPython" or sys.version_info[:2] != (3, 8):
        raise RuntimeError("bootstrap verification requires CPython 3.8")
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise RuntimeError("bootstrap verification requires Linux x86_64")


def _require_target(value: Any) -> None:
    expected = {
        "implementation": "CPython",
        "python_abi": "cp38",
        "system": "Linux",
        "machine": "x86_64",
    }
    if (
        not isinstance(value, Mapping)
        or set(value) != _TARGET_KEYS
        or any(value.get(key) != item for key, item in expected.items())
    ):
        raise ValueError("wheelhouse target does not match CPython 3.8/Linux x86_64")
    version = value.get("python_version")
    if not isinstance(version, str) or not version.startswith("3.8."):
        raise ValueError("wheelhouse target Python version is not 3.8.x")


def _require_lock(value: Any, lock_file: Path) -> None:
    if not isinstance(value, Mapping) or set(value) != _INPUT_KEYS:
        raise ValueError("wheelhouse inputs must be an object")
    if value.get("build_tools") != _BUILD_TOOLS:
        raise ValueError("wheelhouse build tools do not match the reviewed baseline")
    if value.get("pytorch") != "torch==2.4.1+cpu":
        raise ValueError("wheelhouse PyTorch does not match the reviewed CPU baseline")
    runtime_lock = value.get("runtime_lock")
    if not isinstance(runtime_lock, Mapping) or set(runtime_lock) != _RUNTIME_LOCK_KEYS:
        raise ValueError("wheelhouse runtime lock metadata must be an object")
    if runtime_lock.get("logical_path") != (
        "deployment/docker/requirements-service-py38.lock"
    ):
        raise ValueError("wheelhouse runtime lock logical path is invalid")
    if runtime_lock.get("sha256") != file_sha256(lock_file):
        raise ValueError("wheelhouse runtime lock SHA-256 mismatch")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse-dir", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--lock-file", required=True, type=Path)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--feature", action="append", default=[], choices=tuple(_profiles["PROFILE_LOCKS"]),
                        help="Expected optional runtime profile; repeat for distinct profiles.")
    return parser


def main(argv: _typing.Union[Sequence[str], None] = None) -> int:
    args = build_parser().parse_args(argv)
    result = verify_bootstrap(
        wheelhouse_dir=args.wheelhouse_dir,
        manifest_path=args.manifest,
        lock_file=args.lock_file,
        expected_manifest_sha256=args.expected_manifest_sha256,
        features=args.feature,
    )
    print(
        json.dumps(
            {
                "verified": True,
                "file_count": result["file_count"],
                "aggregate_sha256": result["aggregate_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
