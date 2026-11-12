"""Prove and close committed seeded delivery failures without training or retry."""

import copy
import re
from datetime import datetime
from functools import partial
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_failure_completion import _close_failure, _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_export_settlement import settle_seeded_export
from dsnnml.service.tpe_seed_publication_settlement import settle_seeded_publication
from dsnnml.service.tpe_seed_settlement import (
    DELIVERY_FIELD,
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
    SETTLEMENT_FIELD,
)

_capture = partial(capture_delivery_authorities, _contract=SEEDED_CONTRACT)
_DIRECTORY = "seeded-tpe-delivery-failure-completion"


@reuse_seeded_evidence
def inspect_seeded_delivery_failure(repository, jobs_root, run_id, *, cancellation_token=None, _closed=False):
    """Reprove owned export failure, full ancestry, selection and cumulative cost."""
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = _capture(repository, before, cancellation_token=cancellation_token)
    run = before["run"]
    fields = {SEED_RETRY_FIELD, SETTLEMENT_FIELD, DELIVERY_FIELD, EXPORT_SETTLEMENT_FIELD}
    if "tpe_seed_delivery_recovery" in run:
        fields = {"tpe_seed_delivery_recovery", DELIVERY_FIELD, EXPORT_SETTLEMENT_FIELD}
    publication = PUBLICATION_FIELD in run or PUBLICATION_SETTLEMENT_FIELD in run
    if publication:
        fields |= {PUBLICATION_FIELD, PUBLICATION_SETTLEMENT_FIELD}
    if (len(authorities) < 2 or run.get("status") != ("failed" if _closed else "running")
            or {key for key in run if key.startswith("tpe_")} != fields):
        raise ValueError("seeded delivery close requires a committed export failure")
    bill = run.get(PUBLICATION_SETTLEMENT_FIELD if publication else EXPORT_SETTLEMENT_FIELD)
    if not isinstance(bill, dict) or bill.get("phase") != "failed":
        raise ValueError("seeded delivery close requires a failed owned settlement")
    root = Path(jobs_root).absolute() / run_id
    paths = [root / "order.json", root / "status.json", root / "seeded-tpe-export-reserved.json"]
    raws = [_read(path) for path in paths]
    if _decode(raws[0]) != before["order"] or (_closed and _decode(raws[1]) != run):
        raise ValueError("seeded delivery close replicas differ")
    if _closed:
        paths += [root / _DIRECTORY / name for name in ("entry.json", "run.json")]
        raws += [_read(path) for path in paths[-2:]]
        entry = _decode(raws[-2])
        keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
                "status_before_sha256", "finished_at", "error"}
        if (not isinstance(entry, dict) or set(entry) != keys
                or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
                or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
                or not isinstance(entry["evidence"], dict) or entry["order_sha256"] != _digest(before["order"])
                or not isinstance(entry["status_before_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["status_before_sha256"])
                or not isinstance(entry["error"], str) or not entry["error"].strip() or len(entry["error"]) > 1024
                or not isinstance(entry["finished_at"], str)
                or datetime.fromisoformat(entry["finished_at"]).tzinfo is None
                or _final(entry) != run or raws[-1] != _bytes(run)
                or entry["evidence"].get("authority_sha256") != _digest(
                    [*authorities[:-1], {**before, "run": entry["before_run"]}])):
            raise ValueError("closed seeded delivery failure differs from committed intent")
    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if publication:
        report = settle_seeded_publication(repository, request, before["order"], run[EXPORT_SETTLEMENT_FIELD],
            cancellation_token=cancellation_token, mode="failed", _read_only=True,
            _closed_status="failed" if _closed else None)
    else:
        report = settle_seeded_export(repository, request, before["order"], _decode(raws[2]),
            cancellation_token=cancellation_token, _read_only=True, _closed_status="failed" if _closed else None)
    if (report != bill or _capture(repository, before, cancellation_token=cancellation_token) != authorities
            or [_read(path) for path in paths] != raws):
        raise ValueError("seeded delivery failure evidence changed")
    evidence = dict(version="seeded-tpe-delivery-failure-evidence-v1", run_id=run_id, phase="failed",
        stage="publication" if publication else "export", authority_sha256=_digest(authorities), bill_sha256=_digest(bill),
        charged_seconds=bill["charged_seconds"], remaining_seconds=bill["remaining_seconds"],
        reserved_epochs=bill["reserved_epochs"], training_performed=False, recovery_authorized=False)
    if _closed and {k: v for k, v in evidence.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("closed seeded delivery evidence differs")
    return evidence


def close_seeded_delivery_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close re-proven failure only; no training, export, publication or recovery."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name=_DIRECTORY, inspect_running=inspect_seeded_delivery_failure,
        inspect_closed=partial(inspect_seeded_delivery_failure, _closed=True), _capture=_capture)
