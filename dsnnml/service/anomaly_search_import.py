"""Internal cross-Run checkpoint transfer, not public recovery admission."""

import hashlib
import json
import tempfile
import time
from dataclasses import replace
from pathlib import Path

from dsnnml.service.anomaly_search_evidence import trial_checkpoint, trial_fingerprint
from dsnnml.service.anomaly_search_preview import _progress, preview_recovery
from dsnnml.service.cnn_search_evidence import _io_path, _regular_file
from dsnnml.training.hpo import _budget_check


def _copy_verified(source, destination, digest, check):
    source = _regular_file(source)
    destination = _io_path(destination)
    size = source.stat().st_size
    observed = 0
    checksum = hashlib.sha256()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as incoming, destination.open("xb") as outgoing:
        while True:
            check()
            chunk = incoming.read(min(1024 * 1024, size - observed + 1))
            if not chunk:
                break
            observed += len(chunk)
            if observed > size:
                raise ValueError("Transformer recovery source grew during import")
            checksum.update(chunk)
            outgoing.write(chunk)
    if observed != size or checksum.hexdigest() != digest:
        raise ValueError("Transformer recovery import digest differs")


def import_recovery(context, source_root, target_root, dataset_sha256, *, source_run_id,
                    source_status, charged_elapsed_seconds, cancellation_token=None):
    """Stage only verified data/checkpoints and a receipt, then publish once.

    Caller owns source authorization and exclusive destination Run allocation.
    Receipt charges must be persisted by the admission layer even on failure;
    this helper does not establish a global ledger or authorize a retry.
    """
    started = time.monotonic()
    source_root, target_root = Path(source_root).absolute(), Path(target_root).absolute()
    if (not context.runtime.run_id or context.runtime.run_id == source_run_id
            or target_root.exists() or target_root.is_symlink()
            or target_root.parent.resolve(strict=True) != target_root.parent
            or source_root == target_root or source_root in target_root.parents):
        raise ValueError("Transformer recovery requires a distinct new Run destination")
    observed = preview_recovery(context, source_root, dataset_sha256, source_run_id=source_run_id,
        source_status=source_status, charged_elapsed_seconds=charged_elapsed_seconds,
        cancellation_token=cancellation_token)
    total = context.parameters["hpo"]["timeout_seconds"]
    remaining = total - charged_elapsed_seconds - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError("Transformer recovery import budget exhausted")
    check = _budget_check(remaining, cancellation_token)
    candidates = observed["search_identity"]["value"]["candidates"]
    with tempfile.TemporaryDirectory(prefix="anomaly-import-", dir=str(target_root.parent)) as temporary:
        stage = Path(temporary) / "ready"
        stage.mkdir()
        _copy_verified(source_root / "dataset.npz", stage / "dataset.npz", dataset_sha256, check)
        for item in observed["observations"]:
            check()
            if item["action"] == "start":
                continue
            pointer = item["checkpoint"]
            relative = Path(pointer["path"])
            # Path came from checkpoint_snapshot, not arbitrary request JSON.
            manifest = pointer["manifest"]
            _copy_verified(source_root / relative.parent / manifest["checkpoint_file"],
                stage / relative.parent / manifest["checkpoint_file"], manifest["sha256"], check)
            _copy_verified(source_root / relative, stage / relative, pointer["sha256"], check)
            number = item["trial"]
            trial = replace(context, execution_fingerprint=trial_fingerprint(context.execution_fingerprint,
                dataset_sha256, number, candidates[number - 1]))
            for root in (source_root, stage):
                trial_checkpoint(root, number, trial, candidates[number - 1], expected=pointer,
                                 require_completed=item["action"] != "resume")
        if hashlib.sha256(_progress(source_root / "progress.json")).hexdigest() != observed["progress_sha256"]:
            raise ValueError("Transformer recovery progress changed during import")
        check()
        elapsed = time.monotonic() - started
        receipt = {**observed, "destination_run_id": context.runtime.run_id,
            "import_seconds": elapsed, "charged_elapsed_seconds": charged_elapsed_seconds + elapsed,
            "remaining_seconds": total - charged_elapsed_seconds - elapsed,
            "status": "imported_not_executed", "recovery_authorized": False}
        if receipt["remaining_seconds"] <= 0:
            raise TimeoutError("Transformer recovery import budget exhausted")
        (stage / "recovery.json").write_text(json.dumps(receipt, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        check()
        stage.rename(target_root)
    return receipt
