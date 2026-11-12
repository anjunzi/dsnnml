"""Prepare immutable observations for reserve_retry; never enqueue or reserve.

The repository transaction must compare every returned record. The caller must
also recheck files/qualification before dispatch; this is not a launch permit.
"""

import hashlib
import json
from copy import deepcopy

from dsnnml.service.checkpoint_integrity import checkpoint_identity, inspect_checkpoint
from dsnnml.service.cnn_control_authority import reconstruct_failed_control_attempt
from dsnnml.service.cnn_control_budget import _digest
from dsnnml.service.cnn_control_numerical import MAX_CHECKPOINT_BYTES, preview_control_numerical
from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_recovery import inspect_failed_control_source
from dsnnml.service.cnn_search_exit_evidence import _object, _read


def prepare_control_retry_admission(repository, source_id, config, *, cancellation_token=None):
    source = inspect_failed_control_source(repository, source_id, config)
    numerical = preview_control_numerical(repository, source_id, config, cancellation_token=cancellation_token)
    source["recheck"]()
    if source["evidence"]["remaining_ms"] <= 0:
        raise TimeoutError("control cumulative budget exhausted")
    records, identifier = [], source_id
    while identifier:
        if len(records) >= 32 or identifier in {item["run"]["job_id"] for item in records}:
            raise ValueError("control admission lineage differs")
        record = deepcopy(repository.get_run_with_order(identifier))
        if record is None:
            raise ValueError("control admission source missing")
        records.append(record)
        identifier = record["run"].get("source_job_id")
    if _digest(records) != source["evidence"]["lineage_sha256"]:
        raise ValueError("control admission records changed")
    planned = plan_order_control(records[0]["order"], device="cpu")
    authority = reconstruct_failed_control_attempt(repository, repository.db_path.parent, source_id, planned.plan)
    envelope = authority["request"].envelope
    stem, _ = checkpoint_identity(envelope.component, envelope.node_id, envelope.execution_fingerprint)
    root = repository.db_path.parent / source_id / "checkpoints/in_progress"
    pointer = root / (stem + "-resume.json")

    def recheck():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("control_retry_admission_recheck")
        source["recheck"]()
        authority["recheck"]()
        raw = _read(pointer, 65536)
        manifest = json.loads(raw, object_pairs_hook=_object)
        if (hashlib.sha256(raw).hexdigest() != numerical["manifest_sha256"]
                or manifest.get("sha256") != numerical["checkpoint_sha256"]
                or type(manifest.get("size_bytes")) is not int
                or not 0 < manifest["size_bytes"] <= MAX_CHECKPOINT_BYTES):
            raise ValueError("control admission checkpoint changed")
        consumed = 0
        def consume(amount):
            nonlocal consumed
            consumed += amount
            if consumed > MAX_CHECKPOINT_BYTES + 1024 * 1024:
                raise ValueError("control admission checkpoint read limit")
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("control_retry_checkpoint_read")
        _, verified, status = inspect_checkpoint(root, envelope.component, envelope.node_id,
            envelope.execution_fingerprint, consume=consume)
        if status != "files_verified" or verified != manifest or _read(pointer, 65536) != raw:
            raise ValueError("control admission checkpoint bytes changed")
        source["recheck"]()

    recheck()
    return {"records": deepcopy(records), "source": deepcopy(source["evidence"]),
        "numerical": deepcopy(numerical), "recheck": recheck, "dispatch_authorized": False,
        "recovery_mode": "delivery_only" if numerical["completed_epoch"] == numerical["total_epochs"] else "resume_training"}


def inspect_registered_control_retry(repository, run_id, config, *, cancellation_token=None):
    """Recheck queued evidence before budget reservation; never dispatch here.

    Once budget is reserved the bound dispatch/clock owns its authority checks.
    This full-source comparison intentionally rejects any intervening charge.
    """
    from dsnnml.service.cnn_control_retry_claim import FIELD, recovery_claim

    record = deepcopy(repository.get_run_with_order(run_id))
    if (record is None or record["run"].get("status") not in ("pending", "running")
            or not isinstance(record["run"].get(FIELD), dict)):
        raise ValueError("registered control retry claim missing or inactive")
    run = record["run"]
    guard = prepare_control_retry_admission(repository, run.get("source_job_id"), config,
                                            cancellation_token=cancellation_token)
    if (record["order"] != guard["records"][0]["order"]
            or recovery_claim(guard["records"], run, guard) != run[FIELD]):
        raise ValueError("registered control retry evidence changed")

    def recheck():
        guard["recheck"]()
        if repository.get_run_with_order(run_id) != record:
            raise ValueError("registered control retry changed before reservation")

    recheck()
    return {**guard, "attempt": record, "recheck": recheck}
