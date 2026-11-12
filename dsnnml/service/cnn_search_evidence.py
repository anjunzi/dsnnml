"""Bounded checkpoint byte checks, not permission to restore model state."""

import hashlib
import json
import math
import re
from pathlib import Path

from dsnnml._paths import io_path as _io_path
from dsnnml._paths import plain_path as _plain_path

MAX_MANIFEST_BYTES = 65536
MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024


def _regular_file(path):
    path = _io_path(path)
    if _plain_path(path.resolve(strict=True)) != _plain_path(path) or not path.is_file():
        raise ValueError("HPO evidence must be a regular file without redirected paths")
    return path


def checkpoint_snapshot(attempt, trial_number, component, node_id, epochs, expected=None,
                        cancellation_token=None, require_completed=True):
    """Check one service-owned candidate; never deserialize a torch archive.

    A snapshot pins bytes at observation time, not their provenance or training
    semantics. A future importer must independently validate both before use.
    """
    stem = hashlib.sha256((component + "\0" + node_id).encode()).hexdigest()[:20]
    relative = f"trial-{trial_number:03d}/checkpoints/in_progress/{stem}-resume.json"
    try:
        pointer = _regular_file(Path(attempt) / relative)
        with pointer.open("rb") as stream:
            raw = stream.read(MAX_MANIFEST_BYTES + 1)
        if len(raw) > MAX_MANIFEST_BYTES:
            raise ValueError("HPO checkpoint manifest exceeds size limit")
        manifest = json.loads(raw)
        if not isinstance(manifest, dict):
            raise ValueError("HPO checkpoint manifest must be an object")
        for key, value in {"schema_version": "1.0", "kind": "in_progress_training",
                           "component": component, "node_id": node_id}.items():
            if manifest.get(key) != value:
                raise ValueError("HPO checkpoint manifest identity mismatch: " + key)
        epoch = manifest.get("completed_epoch")
        batches = manifest.get("completed_batches", 0)
        if type(epoch) is not int or not 0 <= epoch <= epochs:
            raise ValueError("HPO checkpoint epoch is invalid")
        if require_completed and epoch != epochs:
            raise ValueError("HPO checkpoint is not a completed candidate")
        if type(batches) is not int or batches < 0 or (epoch == epochs and batches != 0):
            raise ValueError("HPO checkpoint has unfinished batch progress")
        if epoch == 0 and batches == 0:
            raise ValueError("HPO checkpoint has no recoverable training progress")
        fingerprint = manifest.get("execution_fingerprint")
        if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
            raise ValueError("HPO checkpoint fingerprint is invalid")
        filename = manifest.get("checkpoint_file")
        if not isinstance(filename, str) or not re.fullmatch(stem + r"-[0-9a-f]{32}\.pt", filename):
            raise ValueError("HPO checkpoint filename is invalid")
        size = manifest.get("size_bytes")
        if type(size) is not int or not 0 < size <= MAX_CHECKPOINT_BYTES:
            raise ValueError("HPO checkpoint exceeds supported size bounds")
        snapshot = {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                    "size_bytes": len(raw), "manifest": manifest,
                    "checkpoint_bytes_revalidated": True}
        if expected is not None and any(expected.get(key) != snapshot[key]
                                        for key in ("path", "sha256", "size_bytes", "manifest")):
            raise ValueError("HPO checkpoint pointer changed since candidate completion")
        checkpoint = _regular_file(pointer.parent / filename)
        if checkpoint.stat().st_size != size:
            raise ValueError("HPO checkpoint size mismatch")
        digest = hashlib.sha256()
        observed = 0
        with checkpoint.open("rb") as stream:
            while True:
                if cancellation_token is not None:
                    cancellation_token.raise_if_requested("hpo_checkpoint_verification")
                chunk = stream.read(min(1024 * 1024, size - observed + 1))
                if not chunk:
                    break
                observed += len(chunk)
                if observed > size:
                    raise ValueError("HPO checkpoint grew during verification")
                digest.update(chunk)
        if observed != size or digest.hexdigest() != manifest.get("sha256"):
            raise ValueError("HPO checkpoint digest mismatch")
        return snapshot
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("HPO checkpoint evidence is missing or unreadable") from error


def validate_trial_record(record, number, parameters, *, require_parameter_count=False):
    if type(record.get("trial")) is not int or record["trial"] != number or record.get("parameters") != parameters:
        raise ValueError("HPO completed candidate order or parameters changed")
    loss = record.get("best_val_loss")
    epoch = record.get("best_epoch")
    if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
        raise ValueError("HPO candidate validation loss must be finite and nonnegative")
    if type(epoch) is not int or not 1 <= epoch <= parameters.get("epochs", 20):
        raise ValueError("HPO candidate best epoch is invalid")
    if require_parameter_count or "trainable_parameter_count" in record:
        from dsnnml.domain.cnn_search_objectives import cnn_trainable_parameter_count

        count = record.get("trainable_parameter_count")
        if type(count) is not int or count != cnn_trainable_parameter_count(parameters):
            raise ValueError("HPO candidate parameter count evidence is missing or inconsistent")
