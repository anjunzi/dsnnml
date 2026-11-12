"""Single-use root publication of independently verified committed exports."""

import copy
import hashlib
import re
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_publication import _node_result
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_publication import _stage_publish
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)

ROOT_PUBLICATION_FIELD = "tpe_seed_root_publication"


def publish_seeded_root_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Publish locally once; no training, export, Run success or external release."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_publication_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root publication requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("root publication Run missing")
    if ROOT_PUBLICATION_FIELD in before["run"]:
        raise OrderConflictError("root publication opportunity already consumed")
    bill = before["run"].get(ROOT_EXPORT_SETTLEMENT_FIELD)
    if (not isinstance(bill, dict) or bill.get("version") != "seeded-tpe-root-export-settlement-v1"
            or bill.get("phase") != "exported" or bill.get("terminal_phase") != "exported"
            or bill.get("run_id") != run_id or bill.get("settlement_performed") is not True
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("root publication requires committed settled export")
    token.seconds = min(token.seconds, bill["remaining_seconds"])
    token.raise_if_requested("root_publication_budget")
    claim = dict(version="seeded-tpe-root-publication-v1", phase="publishing", run_id=run_id,
                 source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False)
    claimed = {**before, "run": {**before["run"], ROOT_PUBLICATION_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("root_publication_claim_commit")
    attempted = receipt_written = False

    def settle(value, success=False):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, [claimed])
            repository._upsert_run(connection, {**claimed["run"], ROOT_PUBLICATION_FIELD: value})
            if success:
                token.raise_if_requested("root_publication_commit")

    try:
        root = Path(jobs_root).absolute() / run_id
        reader = _FrozenCompletionReader(repository, [claimed], [before], token)

        def verify():
            token.raise_if_requested("root_publication_verify")
            actual = settle_root_export(reader, jobs_root, run_id, cancellation_token=token, read_only=True)
            if _bytes(actual) != _bytes(bill):
                raise ValueError("root publication export bill changed")

        verify()
        context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
        context.cancellation_token = token
        receipt_path = root / "seeded-tpe-root-publication.json"

        def mark_attempt():
            nonlocal attempted
            attempted = True

        card, artifacts = _stage_publish(root, bill, context, verify, mark_attempt, receipt_path)
        token.raise_if_requested("root_publication_receipt")
        elapsed = token.elapsed()
        terminal = {**claim, "phase": "published", "publication_elapsed_seconds": elapsed,
                    "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                    "reserved_epochs": bill["reserved_epochs"], "artifacts": artifacts}
        _publish(receipt_path, terminal)
        receipt_written = True
        settle(terminal, success=True)
        return _node_result(context, root, card)
    except Exception as error:
        try:
            if receipt_written:
                raise ValueError("root publication receipt exists but commit is uncertain")
            elapsed = token.elapsed()
            settle({**claim, "phase": "canceled" if isinstance(error, CancellationRequested) else "failed",
                    "publication_elapsed_seconds": elapsed, "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                    "reserved_epochs": bill["reserved_epochs"], "artifacts_may_exist": attempted,
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.seeded_root_publication_settlement_error = str(settlement_error)[:1000]
        raise
