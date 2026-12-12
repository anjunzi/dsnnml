"""Bind actual temporal source bytes to an observation admitted by the service."""

import hashlib
import os
import re

from dsnnml._paths import io_path
from dsnnml.inference.storage_scope import require_independent_path
from dsnnml.service.checkpoint_integrity import (
    MANIFEST_LIMIT,
    checkpoint_identity,
    inspect_checkpoint,
)
from dsnnml.service.s3_temporal_pod_recovery import _bytes, _canonical


def _checked_bytes(path, limit):
    require_independent_path(path)
    try:
        return _bytes(path, limit)
    finally:
        require_independent_path(path)


def _checked_checkpoint(context, root, consume):
    observed = set()

    def guard(path):
        observed.add(path)
        require_independent_path(path)

    try:
        return inspect_checkpoint(root, context.component, context.node_id,
                                  context.execution_fingerprint, consume=consume, read_guard=guard)
    finally:
        # Inspection turns read errors into statuses. Protection must remain a
        # refusal, not an absent/corrupt checkpoint or a reason to try another.
        for path in observed:
            require_independent_path(path)


def require_committed_files(root, stem, allowed, check, *, read_guard=None):
    """Preserve unexplained node files instead of selecting or pruning them."""
    if read_guard is not None:
        read_guard(root)
    try:
        with os.scandir(io_path(root)) as entries:
            iterator, number = iter(entries), 0
            while True:
                if read_guard is not None:
                    read_guard(root)
                try:
                    entry = next(iterator)
                except StopIteration:
                    break
                if read_guard is not None:
                    read_guard(root)
                check("during_temporal_progress_directory")
                if number >= 1024:
                    raise ValueError("temporal progress directory inspection exceeds entry budget")
                if entry.name not in allowed and entry.name.startswith((stem + "-", "." + stem + "-")):
                    raise ValueError("temporal progress has uncommitted or unreferenced node files")
                number += 1
    finally:
        if read_guard is not None:
            read_guard(root)
    check("after_temporal_progress_directory")


def load_progress(context, root, interval, check):
    """Apply the read-only inspector's bounded envelope rules before state loading."""
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES, _load_payload

    stem, expected = checkpoint_identity(context.component, context.node_id, context.execution_fingerprint)
    pointer = root / f"{stem}-resume.json"
    if pointer.is_symlink():
        raise ValueError("temporal progress manifest redirected")
    consumed = 0

    def consume(amount):
        nonlocal consumed
        consumed += amount
        if consumed > MAX_ARTIFACT_BYTES + 1:
            raise ValueError("temporal progress exceeds bounded file size")

    check("before_temporal_progress_load")
    before = _checked_bytes(pointer, MANIFEST_LIMIT) if pointer.exists() else None
    path, manifest, status = _checked_checkpoint(context, root, consume)
    check("after_temporal_progress_files")
    if path is None:
        if status == "manifest_not_found":
            if before is not None:
                raise ValueError("temporal progress manifest disappeared during inspection")
            require_committed_files(root, stem, set(), check, read_guard=require_independent_path)
            if pointer.exists() or pointer.is_symlink():
                raise ValueError("temporal progress manifest appeared during inspection")
        return None, status
    require_committed_files(root, stem, {pointer.name, path.name}, check, read_guard=require_independent_path)
    progress_keys = {"completed_epoch"} | ({"completed_batches"} if interval else set())
    if set(manifest) != set(expected) | progress_keys | {"checkpoint_file", "size_bytes", "sha256"}:
        raise ValueError("temporal progress manifest fields differ")
    require_independent_path(path)
    try:
        payload = _load_payload(path, manifest["sha256"])
    finally:
        require_independent_path(path)
    if (type(payload) is not dict
            or set(payload) != set(expected) | progress_keys | {"ordinary_state", "s3_temporal_checkpoint"}
            or any(_canonical(payload[key]) != _canonical(value) for key, value in expected.items())
            or type(payload["ordinary_state"]) is not dict
            or any(type(payload[key]) is not int or payload[key] < 0 or type(manifest[key]) is not int
                   or payload[key] != manifest[key] for key in progress_keys)):
        raise ValueError("temporal progress payload fields or identity differ")
    consumed = 0
    final_path, final_manifest, _ = _checked_checkpoint(context, root, consume)
    check("after_temporal_progress_load")
    require_committed_files(root, stem, {pointer.name, path.name}, check, read_guard=require_independent_path)
    if final_path != path or final_manifest != manifest or _checked_bytes(pointer, MANIFEST_LIMIT) != before:
        raise ValueError("temporal progress changed during bounded load")
    return payload, "restored"


def verify_source(context, source_id, claim, check):
    from dsnnml.service.temporal_checkpoint_validation import CONTRACT
    from dsnnml.training.temporal_field_artifact import MAX_ARTIFACT_BYTES

    keys = {"contract", "recovery_authorized", "run_id", "training_id", "node_id", "execution_fingerprint",
            "manifest_sha256", "checkpoint_sha256", "checkpoint_file", "source_identity", "basis_identity",
            "completed_epoch", "completed_batches", "request_sha256"}
    metadata = context.runtime.metadata
    upstream = context.inputs["coefficients"]
    if (type(claim) is not dict or set(claim) != keys or claim["contract"] != CONTRACT
            or claim["recovery_authorized"] is not False or source_id == context.runtime.run_id
            or claim["run_id"] != source_id or claim["training_id"] != metadata["temporal_training_id"]
            or claim["node_id"] != context.node_id or claim["execution_fingerprint"] != context.execution_fingerprint
            or any(type(claim[key]) is not str or re.fullmatch(r"[0-9a-f]{64}", claim[key]) is None for key in (
                "manifest_sha256", "checkpoint_sha256", "source_identity", "basis_identity", "request_sha256"))
            or any(type(claim[key]) is not int or claim[key] < 0 for key in ("completed_epoch", "completed_batches"))
            or any(claim[key] != upstream.metadata.get(key) for key in ("source_identity", "basis_identity"))):
        raise ValueError("ordinary temporal direct checkpoint observation identity differs")
    check("before_temporal_source_observation")
    root = context.runtime.sibling_workspace(source_id) / "checkpoints/in_progress"
    stem, _ = checkpoint_identity(context.component, context.node_id, context.execution_fingerprint)
    pointer = root / f"{stem}-resume.json"
    if hashlib.sha256(_checked_bytes(pointer, MANIFEST_LIMIT)).hexdigest() != claim["manifest_sha256"]:
        raise ValueError("ordinary temporal direct checkpoint observation manifest changed")
    consumed = 0

    def consume(amount):
        nonlocal consumed
        consumed += amount
        if consumed > MAX_ARTIFACT_BYTES + 1:
            raise ValueError("temporal source checkpoint exceeds read budget")

    path, manifest, _ = _checked_checkpoint(context, root, consume)
    check("after_temporal_source_observation")
    if (path is None or path.name != claim["checkpoint_file"] or manifest["sha256"] != claim["checkpoint_sha256"]
            or manifest["completed_epoch"] != claim["completed_epoch"]
            or manifest.get("completed_batches", 0) != claim["completed_batches"]
            or hashlib.sha256(_checked_bytes(pointer, MANIFEST_LIMIT)).hexdigest() != claim["manifest_sha256"]):
        raise ValueError("ordinary temporal direct checkpoint observation files changed")
    require_committed_files(root, stem, {pointer.name, path.name}, check, read_guard=require_independent_path)
    if hashlib.sha256(_checked_bytes(pointer, MANIFEST_LIMIT)).hexdigest() != claim["manifest_sha256"]:
        raise ValueError("ordinary temporal direct checkpoint observation manifest changed")
    return path, manifest
