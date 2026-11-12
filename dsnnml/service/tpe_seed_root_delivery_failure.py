"""Read-only proof of an explicitly failed, committed root delivery stage.

This observation cannot close a Run, dispatch recovery or authorize training.
Unknown, interrupted and canceled delivery outcomes remain excluded.
"""

import copy
import re
from datetime import datetime
from functools import partial
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_failure_completion import _close_failure, _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_root_delivery import ROOT_DELIVERY_FIELD
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_settlement import (
    ROOT_PUBLICATION_SETTLEMENT_FIELD,
    settle_root_publication,
)

_DIRECTORY = "seeded-tpe-root-delivery-failure-completion"
_capture = partial(capture_delivery_authorities, _contract=SEEDED_CONTRACT)


class _ClosedRootReader(_FrozenCompletionReader):
    """Recheck protected closure bytes before exposing the training-only replica."""

    def __init__(self, repository, actual, original, paths, raws, token):
        super().__init__(repository, [actual], [original], token)
        self.paths, self.raws = paths, raws

    def historical_root_status(self, run_id):
        original = self.get_run_with_order(run_id)
        if [_read(path) for path in self.paths] != self.raws:
            raise ValueError("closed root delivery replicas changed")
        return {k: v for k, v in original["run"].items() if not k.startswith("tpe_")}


@reuse_seeded_evidence
def inspect_seeded_root_delivery_failure(repository, jobs_root, run_id, *, cancellation_token=None, _closed=False):
    """Reprove real stop, complete numerical source and cumulative cost, read-only."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_delivery_failure_entry")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = capture_delivery_authorities(repository, before, _contract=SEEDED_CONTRACT,
                                                cancellation_token=token)
    run = before["run"]
    publication = ROOT_PUBLICATION_FIELD in run or ROOT_PUBLICATION_SETTLEMENT_FIELD in run
    fields = {ROOT_DELIVERY_FIELD, ROOT_EXPORT_SETTLEMENT_FIELD}
    if publication:
        fields |= {ROOT_PUBLICATION_FIELD, ROOT_PUBLICATION_SETTLEMENT_FIELD}
    if (len(authorities) != 1 or run.get("job_id") != run_id
            or run.get("status") != ("failed" if _closed else "running")
            or {key for key in run if key.startswith("tpe_")} != fields):
        raise ValueError("root delivery failure requires original running delivery authority")
    bill = run.get(ROOT_PUBLICATION_SETTLEMENT_FIELD if publication else ROOT_EXPORT_SETTLEMENT_FIELD)
    if not isinstance(bill, dict) or bill.get("phase") != "failed":
        raise ValueError("root delivery failure requires failed owned settlement")
    root = Path(jobs_root).absolute() / run_id
    paths = [root / "order.json", root / "status.json"]
    raws = [_read(path) for path in paths]
    # Root delivery leaves the original training status replica untouched.
    # Do not accept an unrelated status merely because the ledger says running.
    original = before
    reader = repository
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
                or _final(entry) != run or raws[-1] != _bytes(run)):
            raise ValueError("closed root delivery intent differs from committed Run")
        original = {**before, "run": entry["before_run"]}
        if entry["evidence"].get("authority_sha256") != _digest([original]):
            raise ValueError("closed root delivery authority differs")
        reader = _ClosedRootReader(repository, before, original, paths, raws, token)
    training_run = {key: value for key, value in original["run"].items() if not key.startswith("tpe_")}
    if _decode(raws[0]) != before["order"] or _decode(raws[1]) != (run if _closed else training_run):
        raise ValueError("root delivery failure replicas differ")
    inspect = settle_root_publication if publication else settle_root_export
    proved = inspect(reader, jobs_root, run_id, cancellation_token=token, read_only=True)
    if (proved != bill or repository.get_run_with_order(run_id) != before
            or [_read(path) for path in paths] != raws):
        raise ValueError("root delivery failure evidence changed")
    token.raise_if_requested("root_delivery_failure_return")
    evidence = dict(version="seeded-tpe-root-delivery-failure-evidence-v1", run_id=run_id, phase="failed",
        stage="publication" if publication else "export", authority_sha256=_digest(authorities),
        bill_sha256=_digest(bill), charged_seconds=bill["charged_seconds"],
        remaining_seconds=bill["remaining_seconds"], reserved_epochs=bill["reserved_epochs"],
        training_performed=False, recovery_authorized=False, writes_performed=False)
    if _closed and {k: v for k, v in evidence.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("closed root delivery stopped evidence differs")
    return evidence


def close_seeded_root_delivery_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close only an independently reproven failed delivery; never dispatch."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name=_DIRECTORY, inspect_running=inspect_seeded_root_delivery_failure,
        inspect_closed=partial(inspect_seeded_root_delivery_failure, _closed=True), _capture=_capture)
