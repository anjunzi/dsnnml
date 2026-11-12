"""Single-slot timed Transformer preview using read-only SQLite in a child.

Process separation is not an OS sandbox or hard memory quota. Failed-preview
debits and transactional admission are responsibilities of the calling service.
"""

import hashlib
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown, run_owned_preview
from dsnnml.service.cnn_search_exit_evidence import _object, _read

TIMEOUT_SECONDS = 45
MAX_REQUEST_BYTES = 8 * 1024 * 1024
MAX_RESULT_BYTES = 2 * 1024 * 1024
_SLOT = threading.BoundedSemaphore(1)


def _snapshot(authority):
    return {"records": authority["records"], "sources": authority["sources"]}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def preview_request(jobs_root, source_id, authority):
    return json.dumps({"jobs_root": str(Path(jobs_root).absolute()), "source_id": source_id,
                       "expected": _snapshot(authority)}, allow_nan=False).encode()


def isolated_anomaly_preview(repository, jobs_root, source_id, *, _reservation=None):
    from dsnnml.service.anomaly_search_authority import inspect_anomaly_stopped_sources

    if not _SLOT.acquire(blocking=False):
        raise ValueError("Transformer recovery preview is busy")
    started = time.monotonic()
    try:
        if _reservation is not None:
            from dsnnml.service.anomaly_preview_budget import transition_preview_start
            if not transition_preview_start(repository, _reservation, start=True):
                raise ValueError("Transformer preview launch permission consumed or closed")
        jobs_root = Path(jobs_root).absolute()
        authority = inspect_anomaly_stopped_sources(repository, jobs_root, source_id, source_only=True)
        expected = _snapshot(authority)
        charge = authority["sources"][source_id]["charged_elapsed_seconds"]
        total = authority["contexts"][source_id].parameters["hpo"]["timeout_seconds"]
        allowance = TIMEOUT_SECONDS
        if _reservation is not None:
            from dsnnml.service.anomaly_preview_budget import FIELD

            root = authority["records"][-1]["run"]
            expected_active = {key: value for key, value in _reservation.items() if key != "root_run_id"}
            if (root["job_id"] != _reservation["root_run_id"] or _reservation["source_run_id"] != source_id
                    or root.get(FIELD, {}).get("active") != expected_active):
                raise ValueError("Transformer preview reservation differs from authority")
            charge = max(charge, _reservation["prior_charged_seconds"])
            allowance = _reservation["reserved_seconds"]
        remaining = min(total - charge, allowance) - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Transformer preview has no remaining budget")
        request = preview_request(jobs_root, source_id, authority)
        if len(request) > MAX_REQUEST_BYTES:
            raise ValueError("Transformer preview request exceeds bounds")
        with tempfile.TemporaryDirectory(prefix="dsnnml-anomaly-preview-") as directory:
            output = Path(directory) / "report.json"
            try:
                stopped = run_owned_preview(
                    [sys.executable, "-m", "dsnnml.service.anomaly_search_isolated_preview", str(output)],
                    request=request, timeout=min(TIMEOUT_SECONDS, remaining))
                if _reservation is not None:
                    from dsnnml.service.anomaly_preview_receipt import persist_preview_exit
                    persist_preview_exit(jobs_root, _reservation, request, stopped)
            except Exception as error:
                # This includes spawn/communication/cleanup and evidence-write
                # failures. No ordinary error path may refund unknown work.
                raise PreviewOwnershipUnknown("Transformer preview exit evidence unavailable") from error
            if stopped["timed_out"]:
                raise TimeoutError("Transformer isolated preview timed out")
            if stopped["tree"]["exitcode"] != 0:
                raise ValueError("Transformer isolated preview failed or source is invalid")
            result = json.loads(_read(output, MAX_RESULT_BYTES), object_pairs_hook=_object)
        authority["recheck"]()
        if (not isinstance(result, dict) or set(result) != {"observation_sha256", "preview"}
                or result["observation_sha256"] != _digest(expected) or not isinstance(result["preview"], dict)):
            raise ValueError("Transformer isolated preview observation differs")
        preview = result["preview"]
        if (preview.get("source_run_id") != source_id or preview.get("numerical_status") != "verified"
                or preview.get("recovery_authorized") is not False
                or preview.get("progress_sha256") != authority["sources"][source_id]["receipt"]["journal_sha256"]):
            raise ValueError("Transformer isolated preview identity differs")
        elapsed = time.monotonic() - started
        if charge + elapsed >= total:
            raise TimeoutError("Transformer preview exhausted search budget")
        # Parent measurement includes spawn, import and exit, not just child work.
        preview.update(verification_seconds=elapsed, charged_elapsed_seconds=charge + elapsed,
                       remaining_seconds=total - charge - elapsed)
        return {**authority, "preview": preview,
                "pending_checks": ["persistent_preview_debit", "transactional_retry_reservation", "execution_recheck"]}
    finally:
        _SLOT.release()


def main():
    raw = sys.stdin.buffer.read(MAX_REQUEST_BYTES + 1)
    if len(raw) > MAX_REQUEST_BYTES:
        raise ValueError("Transformer preview request exceeds bounds")
    import onnx  # noqa: F401 -- Windows ONNX DLLs must precede Torch

    from dsnnml.service.anomaly_search_authority import (
        inspect_anomaly_stopped_sources,
        preview_authoritative_anomaly_recovery,
    )
    from dsnnml.service.order_repository import ReadOnlyRunRepository

    request = json.loads(raw, object_pairs_hook=_object)
    if not isinstance(request, dict) or set(request) != {"jobs_root", "source_id", "expected"}:
        raise ValueError("Transformer preview request fields differ")
    root = Path(request["jobs_root"])
    repository = ReadOnlyRunRepository(root / "control_plane.sqlite3")
    initial = inspect_anomaly_stopped_sources(repository, root, request["source_id"], source_only=True)
    if _snapshot(initial) != request["expected"]:
        raise ValueError("Transformer source changed before isolated preview")
    result = preview_authoritative_anomaly_recovery(repository, root, request["source_id"])
    if _snapshot(result) != request["expected"]:
        raise ValueError("Transformer source changed during isolated preview")
    encoded = json.dumps({"observation_sha256": _digest(request["expected"]), "preview": result["preview"]},
                         allow_nan=False).encode()
    if len(encoded) > MAX_RESULT_BYTES:
        raise ValueError("Transformer preview result exceeds bounds")
    Path(sys.argv[1]).write_bytes(encoded)


if __name__ == "__main__":
    main()
