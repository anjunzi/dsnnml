"""Single-use internal local publication of already verified fixed-seed files."""

import copy
import hashlib
import os
import shutil
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import _sha256, _staging_directory
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_publication import _node_result, _targets
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_export_settlement import settle_seeded_export
from dsnnml.service.tpe_seed_settlement import EXPORT_SETTLEMENT_FIELD, PUBLICATION_FIELD


def publish_seeded_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Claim, revalidate, stage and publish once; no training/export or Run close."""
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("seeded publication Run missing")
    if PUBLICATION_FIELD in before["run"]:
        raise OrderConflictError("seeded publication opportunity already consumed")
    bill = before["run"].get(EXPORT_SETTLEMENT_FIELD)
    if (not isinstance(bill, dict) or bill.get("version") != "seeded-tpe-export-settlement-v1"
            or bill.get("phase") != "exported" or bill.get("terminal_phase") != "exported"
            or bill.get("run_id") != run_id or bill.get("settlement_performed") is not True
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("seeded publication requires committed settled export")
    token = _Deadline(bill["remaining_seconds"], cancellation_token)
    root = Path(jobs_root).absolute() / run_id
    authorities = capture_seeded_retry_chain(repository, root.parent, before["run"]["source_job_id"], run_id,
                                         cancellation_token=token, _contract=SEEDED_CONTRACT)
    if authorities[-1] != before:
        raise ValueError("seeded publication authority changed")
    claim = dict(version="seeded-tpe-publication-v1", phase="publishing", run_id=run_id,
                 source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False)
    claimed = {**before, "run": {**before["run"], PUBLICATION_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("seeded_publication_claim_commit")
    authorities = [*authorities[:-1], claimed]
    attempted = receipt_written = False

    def settle(value, success=False):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], PUBLICATION_FIELD: value})
            if success:
                token.raise_if_requested("seeded_publication_commit")

    try:
        compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
        context = compiled["context"]
        context.cancellation_token = token
        request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        reserved = _decode(_read(root / "seeded-tpe-export-reserved.json"))
        def verify():
            token.raise_if_requested("seeded_publication_verify")
            actual = settle_seeded_export(repository, request, before["order"], reserved,
                                           cancellation_token=token, _publication_claim=claim)
            if actual != bill:
                raise ValueError("seeded publication export bill changed")
        verify()
        receipt_path = root / "seeded-tpe-publication.json"
        def mark_attempt():
            nonlocal attempted
            attempted = True
        card, artifacts = _stage_publish(root, bill, context, verify, mark_attempt, receipt_path)
        token.raise_if_requested("seeded_publication_receipt")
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
                raise ValueError("seeded publication receipt exists but commit is uncertain")
            elapsed = token.elapsed()
            settle({**claim, "phase": "canceled" if isinstance(error, CancellationRequested) else "failed",
                    "publication_elapsed_seconds": elapsed, "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                    "reserved_epochs": bill["reserved_epochs"], "artifacts_may_exist": attempted,
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.seeded_publication_settlement_error = str(settlement_error)[:1000]
        raise


def _stage_publish(root, bill, context, verify, on_attempt, receipt_path):
    """Shared byte publication; caller owns eligibility, claim and terminal."""
    token = context.cancellation_token
    targets = _targets(root)
    all_targets = {**targets, "root_card": root / "card.json"}
    if any(plain_path(io_path(path).resolve()) != path or os.path.lexists(io_path(path))
           for path in [*all_targets.values(), receipt_path]):
        raise ValueError("seeded publication will not overwrite existing or redirected targets")
    sources = {name: root / value["path"] for name, value in bill["artifacts"].items()}
    card = _decode(_read(sources["base_card"]))
    card["artifacts"].update(onnx_step_model=str(targets["model"]), checkpoint=str(targets["checkpoint"]),
                              report=str(targets["report"]))
    with _staging_directory(root) as stage:
        staged = {}
        for key in ("model", "checkpoint", "report"):
            token.raise_if_requested("seeded_publication_copy")
            staged[key] = stage / key
            shutil.copyfile(io_path(sources[key]), io_path(staged[key]))
            if _sha256(staged[key], context) != bill["artifacts"][key]["sha256"]:
                raise ValueError("seeded publication staged bytes changed")
        for key in ("base_card", "root_card"):
            staged[key] = stage / key
            _publish(staged[key], card)
        verify()
        for key, path in all_targets.items():
            token.raise_if_requested("seeded_publication_link")
            io_path(path.parent).mkdir(parents=True, exist_ok=True)
            if plain_path(io_path(path).resolve()) != path:
                raise ValueError("seeded publication target redirected during staging")
            on_attempt()
            os.link(io_path(staged[key]), io_path(path))  # Atomic no-overwrite; retain partial publication.
    artifacts = {name: dict(path=path.relative_to(root).as_posix(), sha256=_sha256(path, context))
                 for name, path in all_targets.items()}
    return card, artifacts
