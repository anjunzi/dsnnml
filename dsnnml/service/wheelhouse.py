"""Build and verify the offline CPython 3.8/Linux CPU wheelhouse."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlsplit

from packaging.tags import sys_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

from dsnnml.service.wheel_archive import verify_archive
from dsnnml.service.wheel_dependencies import verify_dependency_closure
from dsnnml.service.wheelhouse_profiles import extend_with_profiles, manifest_version, profile_locks

BUILD_TOOL_REQUIREMENTS = ("pip==25.0.1", "setuptools==75.3.2", "wheel==0.45.1")
PYTORCH_REQUIREMENT = "torch==2.4.1"
PYTORCH_WHEEL_VERSION = "2.4.1+cpu"
MANIFEST_NAME = "wheelhouse-manifest.json"

_PINNED_REQUIREMENT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)$")


def prepare_wheelhouse(
    *,
    output_dir: Path,
    lock_file: Path,
    index_url: str,
    pytorch_cpu_index_url: str,
    features: Sequence[str] = (),
) -> Dict[str, Any]:
    """Download exact binary wheels and write a verified, credential-free manifest."""
    require_linux_cpython38()
    require_empty_directory(output_dir)
    validate_index_url(index_url, "general package index")
    validate_index_url(pytorch_cpu_index_url, "PyTorch CPU package index")
    selected, locks = profile_locks(lock_file, features)
    expected = expected_distributions(lock_file, features=selected)

    _download(
        output_dir,
        index_url,
        ["--requirement", str(lock_file), *BUILD_TOOL_REQUIREMENTS,
         *[arg for path in locks for arg in ("--requirement", str(path))]],
    )
    _download(output_dir, pytorch_cpu_index_url, [PYTORCH_REQUIREMENT])

    manifest = build_wheelhouse_manifest(
        output_dir=output_dir,
        lock_file=lock_file,
        expected=expected,
        features=selected,
    )
    write_new_manifest(output_dir / MANIFEST_NAME, manifest)
    return manifest


def verify_wheelhouse(*, wheelhouse_dir: Path, lock_file: Path,
                     features: Sequence[str] = ()) -> Dict[str, Any]:
    """Recompute and compare every field of an existing wheelhouse manifest."""
    require_linux_cpython38()
    manifest_path = wheelhouse_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"wheelhouse manifest does not exist: {manifest_path}")
    try:
        loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError("wheelhouse manifest is not valid JSON") from exc
    if not isinstance(loaded, dict):
        raise ValueError("wheelhouse manifest must contain a JSON object")
    generated_at = loaded.get("generated_at")
    if not isinstance(generated_at, str):
        raise ValueError("wheelhouse manifest generated_at must be a timestamp")
    try:
        observed_at = datetime.fromisoformat(generated_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("wheelhouse manifest generated_at must be a timestamp") from exc
    if observed_at.tzinfo is None:
        raise ValueError("wheelhouse manifest generated_at must include a timezone")

    rebuilt = build_wheelhouse_manifest(
        output_dir=wheelhouse_dir,
        lock_file=lock_file,
        expected=expected_distributions(lock_file, features=features),
        features=features,
        generated_at=generated_at,
        allowed_non_wheel_names=(MANIFEST_NAME,),
    )
    if loaded != rebuilt:
        raise ValueError("wheelhouse manifest does not match the current files and inputs")
    return rebuilt


def require_linux_cpython38() -> None:
    if platform.python_implementation() != "CPython":
        raise RuntimeError("wheelhouse must be generated with CPython")
    if sys.version_info[:2] != (3, 8):
        raise RuntimeError("wheelhouse must be generated with CPython 3.8")
    if platform.system() != "Linux" or platform.machine() not in {"x86_64", "AMD64"}:
        raise RuntimeError("wheelhouse must be generated on Linux x86_64")


def require_empty_directory(path: Path) -> None:
    if not path.is_dir():
        raise FileNotFoundError(f"wheelhouse output directory does not exist: {path}")
    if any(path.iterdir()):
        raise FileExistsError(f"wheelhouse output directory must be empty: {path}")


def validate_index_url(value: str, label: str) -> None:
    if (
        not isinstance(value, str)
        or not value
        or any(character.isspace() or ord(character) < 32 for character in value)
    ):
        raise ValueError(
            f"{label} URL must be a non-empty value without whitespace or control characters"
        )
    parsed = urlsplit(value)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"{label} URL must use HTTPS and include a host")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"{label} URL must not contain credentials")
    if parsed.query or parsed.fragment:
        raise ValueError(f"{label} URL must not contain a query or fragment")


def parse_lock_file(path: Path) -> Dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"runtime lock file does not exist: {path}")
    requirements: Dict[str, str] = {}
    for number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PINNED_REQUIREMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"runtime lock line {number} is not an exact pin: {line}")
        name, version = canonicalize_name(match.group(1)), match.group(2)
        if name in requirements:
            raise ValueError(f"runtime lock contains duplicate distribution: {name}")
        requirements[name] = version
    if not requirements:
        raise ValueError("runtime lock contains no requirements")
    return requirements


def expected_distributions(lock_file: Path, *, features: Sequence[str] = ()) -> Dict[str, str]:
    expected = parse_lock_file(lock_file)
    for requirement in BUILD_TOOL_REQUIREMENTS:
        match = _PINNED_REQUIREMENT.fullmatch(requirement)
        assert match is not None
        name, version = canonicalize_name(match.group(1)), match.group(2)
        if name in expected:
            raise ValueError(f"build tool must not be duplicated in runtime lock: {name}")
        expected[name] = version
    if "torch" in expected:
        raise ValueError("PyTorch must not be duplicated in runtime lock")
    expected["torch"] = PYTORCH_WHEEL_VERSION
    _selected, locks = profile_locks(lock_file, features)
    return extend_with_profiles(expected, locks)


def build_wheelhouse_manifest(
    *,
    output_dir: Path,
    lock_file: Path,
    expected: Mapping[str, str],
    generated_at: Optional[str] = None,
    allowed_non_wheel_names: Sequence[str] = (),
    features: Sequence[str] = (),
) -> Dict[str, Any]:
    selected, locks = profile_locks(lock_file, features)
    if selected and dict(expected) != expected_distributions(lock_file, features=selected):
        raise ValueError("profile expectations must match bound locks")
    files = _inspect_wheels(output_dir, expected, allowed_non_wheel_names,
                           check_dependencies=bool(selected))
    aggregate = hashlib.sha256()
    for item in files:
        aggregate.update(f"{item['sha256']}  {item['filename']}\n".encode())
    manifest = {
        "schema_version": manifest_version(selected),
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(),
        "complete": True,
        "target": {
            "implementation": "CPython",
            "python_version": platform.python_version(),
            "python_abi": "cp38",
            "system": "Linux",
            "machine": "x86_64",
        },
        "inputs": {
            "runtime_lock": {
                "logical_path": "deployment/docker/requirements-service-py38.lock",
                "sha256": file_sha256(lock_file),
            },
            "build_tools": list(BUILD_TOOL_REQUIREMENTS),
            "pytorch": f"torch=={PYTORCH_WHEEL_VERSION}",
        },
        "file_count": len(files),
        "aggregate_sha256": f"sha256:{aggregate.hexdigest()}",
        "files": files,
    }
    if selected:
        manifest["inputs"].update(features=selected, feature_locks=[
            {"logical_path": "deployment/docker/" + path.name, "sha256": file_sha256(path)}
            for path in locks])
    return manifest


def _inspect_wheels(
    output_dir: Path,
    expected: Mapping[str, str],
    allowed_non_wheel_names: Sequence[str] = (),
    *, check_dependencies: bool = False,
) -> List[Dict[str, Any]]:
    allowed = set(allowed_non_wheel_names)
    entries = [path for path in output_dir.iterdir() if path.name not in allowed]
    unexpected = [
        path.name
        for path in entries
        if path.is_symlink() or not path.is_file() or path.suffix != ".whl"
    ]
    if unexpected:
        raise ValueError(f"wheelhouse contains non-wheel entries: {sorted(unexpected)}")

    found: Dict[str, Tuple[str, Path]] = {}
    # Tag probing can import platform compatibility helpers; it is invariant
    # across files in this verification, but must not be cached across calls.
    compatible_tags = frozenset(sys_tags()) if entries else frozenset()
    for path in entries:
        try:
            distribution, version, _build, tags = parse_wheel_filename(path.name)
        except ValueError as exc:
            raise ValueError(f"invalid wheel filename: {path.name}") from exc
        name = canonicalize_name(distribution)
        if not tags.intersection(compatible_tags):
            raise ValueError(f"wheel is incompatible with the current interpreter: {path.name}")
        if name in found:
            raise ValueError(f"wheelhouse contains duplicate distribution: {name}")
        found[name] = (str(version), path)

    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    mismatched = sorted(
        f"{name}: expected {expected[name]}, found {found[name][0]}"
        for name in set(expected) & set(found)
        if found[name][0] != expected[name]
    )
    if missing or extra or mismatched:
        raise ValueError(
            "wheelhouse does not match expected distributions: "
            f"missing={missing}, extra={extra}, mismatched={mismatched}"
        )

    files = []
    metadata = {}
    for name, (version, path) in found.items():
        metadata[name] = verify_archive(path, name, version)
        files.append(
            {
                "distribution": name,
                "version": version,
                "filename": path.name,
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
        )
    if check_dependencies:
        verify_dependency_closure(metadata, expected, python_version=platform.python_version())
    return sorted(files, key=lambda item: item["filename"].lower())


def _download(output_dir: Path, index_url: str, requirements: Sequence[str]) -> None:
    command = [
        sys.executable,
        "-m",
        "pip",
        "download",
        "--disable-pip-version-check",
        "--no-cache-dir",
        "--only-binary=:all:",
        "--no-deps",
        "--dest",
        str(output_dir),
        "--index-url",
        index_url,
        *requirements,
    ]
    # PIP_EXTRA_INDEX_URL/PIP_FIND_LINKS and host config files can silently
    # broaden the explicit source. Isolate only this child; retain proxies and
    # ordinary OS settings without mutating the caller's environment.
    environment = {key: value for key, value in os.environ.items()
                   if not key.upper().startswith("PIP_")}
    environment["PIP_CONFIG_FILE"] = os.devnull
    subprocess.run(command, check=True, env=environment)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def write_new_manifest(path: Path, payload: Mapping[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite wheelhouse manifest: {path}")
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
