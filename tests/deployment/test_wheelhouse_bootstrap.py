from __future__ import annotations

import json
import typing as _typing
from pathlib import Path

import pytest

from scripts import verify_wheelhouse_bootstrap as bootstrap


def _manifest(tmp_path: Path, lock_file: Path) -> _typing.Tuple[Path, Path]:
    wheelhouse = tmp_path / "wheelhouse"
    wheelhouse.mkdir()
    files = []
    aggregate = bootstrap.hashlib.sha256()
    for index in range(47):
        filename = f"demo{index}-1.0-py3-none-any.whl"
        path = wheelhouse / filename
        path.write_bytes(f"wheel-{index}".encode())
        digest = bootstrap.file_sha256(path)
        files.append(
            {
                "distribution": f"demo{index}",
                "version": "1.0",
                "filename": filename,
                "size_bytes": path.stat().st_size,
                "sha256": digest,
            }
        )
        aggregate.update(f"{digest}  {filename}\n".encode())
    manifest = {
        "schema_version": "3.0",
        "generated_at": "2026-08-12T00:00:00+00:00",
        "complete": True,
        "target": {
            "implementation": "CPython",
            "python_version": "3.8.20",
            "python_abi": "cp38",
            "system": "Linux",
            "machine": "x86_64",
        },
        "inputs": {
            "runtime_lock": {
                "logical_path": "deployment/docker/requirements-service-py38.lock",
                "sha256": bootstrap.file_sha256(lock_file),
            },
            "build_tools": ["pip==25.0.1", "setuptools==75.3.2", "wheel==0.45.1"],
            "pytorch": "torch==2.4.1+cpu",
        },
        "file_count": 47,
        "aggregate_sha256": f"sha256:{aggregate.hexdigest()}",
        "files": files,
    }
    manifest_path = wheelhouse / "wheelhouse-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return wheelhouse, manifest_path


def test_bootstrap_verifies_closed_hashed_file_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lock_file = tmp_path / "runtime.lock"
    lock_file.write_text("demo==1\n", encoding="utf-8")
    wheelhouse, manifest = _manifest(tmp_path, lock_file)
    monkeypatch.setattr(bootstrap, "_require_target_runtime", lambda: None)

    result = bootstrap.verify_bootstrap(
        wheelhouse_dir=wheelhouse,
        manifest_path=manifest,
        lock_file=lock_file,
        expected_manifest_sha256=bootstrap.file_sha256(manifest),
    )

    assert result["file_count"] == 47


def test_bootstrap_rejects_unreviewed_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lock_file = tmp_path / "runtime.lock"
    lock_file.write_text("demo==1\n", encoding="utf-8")
    wheelhouse, manifest = _manifest(tmp_path, lock_file)
    monkeypatch.setattr(bootstrap, "_require_target_runtime", lambda: None)

    with pytest.raises(ValueError, match="reviewed value"):
        bootstrap.verify_bootstrap(
            wheelhouse_dir=wheelhouse,
            manifest_path=manifest,
            lock_file=lock_file,
            expected_manifest_sha256="sha256:" + "0" * 64,
        )


def test_bootstrap_rejects_tampered_or_extra_wheel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lock_file = tmp_path / "runtime.lock"
    lock_file.write_text("demo==1\n", encoding="utf-8")
    wheelhouse, manifest = _manifest(tmp_path, lock_file)
    reviewed = bootstrap.file_sha256(manifest)
    monkeypatch.setattr(bootstrap, "_require_target_runtime", lambda: None)
    (wheelhouse / "extra.whl").write_bytes(b"extra")

    with pytest.raises(ValueError, match="unexpected"):
        bootstrap.verify_bootstrap(
            wheelhouse_dir=wheelhouse,
            manifest_path=manifest,
            lock_file=lock_file,
            expected_manifest_sha256=reviewed,
        )


def test_bootstrap_rejects_changed_dependency_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    lock_file = tmp_path / "runtime.lock"
    lock_file.write_text("demo==1\n", encoding="utf-8")
    wheelhouse, manifest = _manifest(tmp_path, lock_file)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["inputs"]["pytorch"] = "torch==2.4.1+cu121"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(bootstrap, "_require_target_runtime", lambda: None)

    with pytest.raises(ValueError, match="CPU baseline"):
        bootstrap.verify_bootstrap(
            wheelhouse_dir=wheelhouse,
            manifest_path=manifest,
            lock_file=lock_file,
            expected_manifest_sha256=bootstrap.file_sha256(manifest),
        )
