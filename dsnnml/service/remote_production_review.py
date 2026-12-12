"""Prevalidate and seal a complete R4.4 production evidence bundle."""

from __future__ import annotations

import json
import os
import tempfile
import typing as _typing
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

from dsnnml.service.docker_isolation_cli import write_new_json
from dsnnml.service.remote_evidence_manifest import build_target_evidence_manifest
from dsnnml.service.remote_production_gate import build_remote_production_gate


def seal_remote_production_review(
    *,
    plan: Mapping[str, Any],
    preflight_path: Path,
    fault_gate_path: Path,
    record_paths: Sequence[Path],
    manifest_output: Path,
    gate_output: Path,
    generated_at: _typing.Union[datetime, None] = None,
) -> _typing.Tuple[_typing.Dict[str, Any], _typing.Dict[str, Any]]:
    """Validate both outputs before sealing them as immutable JSON files."""
    bundle_dir = manifest_output.parent.resolve()
    if gate_output.parent.resolve() != bundle_dir:
        raise ValueError("manifest and production gate outputs must share one bundle directory")
    if manifest_output.resolve() == gate_output.resolve():
        raise ValueError("manifest and production gate outputs must use different paths")
    for path, label in (
        (manifest_output, "target evidence manifest"),
        (gate_output, "production gate report"),
    ):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {label}: {path}")
    if not bundle_dir.is_dir():
        raise FileNotFoundError(f"production evidence bundle directory is missing: {bundle_dir}")

    manifest = build_target_evidence_manifest(
        bundle_dir=bundle_dir,
        plan=plan,
        preflight_path=preflight_path,
        fault_gate_path=fault_gate_path,
        record_paths=record_paths,
    )
    temporary_path = _write_temporary_manifest(bundle_dir, manifest)
    try:
        gate = build_remote_production_gate(
            preflight_path,
            fault_gate_path,
            temporary_path,
            generated_at=generated_at,
        )
    finally:
        temporary_path.unlink(missing_ok=True)

    write_new_json(manifest_output, manifest)
    write_new_json(gate_output, gate)
    return manifest, gate


def _write_temporary_manifest(bundle_dir: Path, manifest: Mapping[str, Any]) -> Path:
    descriptor, name = tempfile.mkstemp(
        dir=str(bundle_dir), prefix=".target-evidence-review-", suffix=".json"
    )
    path = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(manifest, stream, ensure_ascii=False, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path
