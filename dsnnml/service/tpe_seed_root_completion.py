"""Read-only root completion evidence; an observation is not success authority."""

import copy
import hashlib
import re
from pathlib import Path

from dsnnml.service.acceptance import evaluate_acceptance, variable_units_from_bindings
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_seed_completion import _digest, _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_inspection import load_published_seeded_root_delivery
from dsnnml.service.tpe_seed_root_publication_settlement import (
    ROOT_PUBLICATION_SETTLEMENT_FIELD,
    settle_root_publication,
)


def inspect_seeded_root_completion(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove a running root's published delivery and frozen acceptance rules.

    No ledger/file writes, training or Run admission. A final owner must reverify
    these records and artifacts; this detached result is not a bearer permit.
    """
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_completion_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root completion requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    _limit_deadline(token, run, bill_field=ROOT_PUBLICATION_SETTLEMENT_FIELD)
    bill, publication = run.get(ROOT_PUBLICATION_SETTLEMENT_FIELD), run.get(ROOT_PUBLICATION_FIELD)
    if (run.get("job_id") != run_id or run.get("root_job_id") != run_id or run.get("source_job_id") != ""
            or type(run.get("attempt")) is not int or run["attempt"] != 1 or run.get("status") != "running"
            or run.get("internal_execution_contract") != SEEDED_CONTRACT
            or not isinstance(bill, dict) or bill.get("phase") != "published"
            or bill.get("settlement_performed") is not True or bill.get("run_success_authorized") is not False
            or not isinstance(publication, dict) or publication.get("phase") != "published"):
        raise ValueError("root completion requires running committed settled publication")
    root = Path(jobs_root).absolute() / run_id
    reader = _FrozenCompletionReader(repository, [before], [before], token)
    # Settlement is separately proved before and after delivery inspection.
    # Remove only that field for delivery reads to avoid recursive reproof.
    base = {**before, "run": {k: v for k, v in run.items() if k != ROOT_PUBLICATION_SETTLEMENT_FIELD}}
    delivery_reader = _FrozenCompletionReader(repository, [before], [base], token)

    def verify_bill():
        actual = settle_root_publication(reader, jobs_root, run_id, cancellation_token=token, read_only=True)
        if _bytes(actual) != _bytes(bill):
            raise ValueError("root completion settlement differs")

    verify_bill()
    delivered = load_published_seeded_root_delivery(delivery_reader, jobs_root, run_id, cancellation_token=token)
    delivery = _bytes(delivered.to_transport_dict())
    summary = copy.deepcopy(delivered.outputs.get("summary"))
    raw_card = _read(root / "card.json")
    card = _decode(raw_card)
    if not isinstance(summary, dict) or not isinstance(card, dict):
        raise ValueError("root completion requires published metrics and card")
    order = before["order"]
    token.raise_if_requested("root_completion_acceptance")
    acceptance = evaluate_acceptance(order.get("acceptance_criteria", []), summary, card,
                                    variable_units=variable_units_from_bindings(order.get("data_bindings")))
    evidence = dict(version="seeded-tpe-root-completion-evidence-v1", run_id=run_id,
        order_sha256=_digest(order), authority_sha256=_digest([before]),
        publication_sha256=_digest(publication), settlement_sha256=_digest(bill),
        published_card_sha256=hashlib.sha256(raw_card).hexdigest(), delivery_sha256=hashlib.sha256(delivery).hexdigest(),
        summary={**summary, "acceptance_status": acceptance["status"], "acceptance": copy.deepcopy(acceptance)},
        acceptance=copy.deepcopy(acceptance), final_card={**copy.deepcopy(card), "acceptance": copy.deepcopy(acceptance)},
        charged_seconds=bill["charged_seconds"], remaining_seconds=bill["remaining_seconds"],
        reserved_epochs=bill["reserved_epochs"], run_success_authorized=False)
    _bytes(evidence)
    verify_bill()
    if (_bytes(load_published_seeded_root_delivery(delivery_reader, jobs_root, run_id,
            cancellation_token=token).to_transport_dict()) != delivery or _read(root / "card.json") != raw_card
            or reader.get_run_with_order(run_id) != before):
        raise ValueError("root completion evidence changed during acceptance")
    token.raise_if_requested("root_completion_return")
    return evidence


def _close_failed_finalization(repository, jobs_root, run_id, failure):
    from dsnnml.service.tpe_seed_root_finalization_settlement import (
        ROOT_FINALIZATION_SETTLEMENT_FIELD,
    )
    from dsnnml.service.tpe_seed_root_settlement_reconciliation import (
        reconcile_stopped_root_settlement,
    )
    from dsnnml.service.tpe_seed_root_settlement_supervision import (
        execute_owned_root_finalization_settlement,
        load_owned_root_finalization_settlement,
    )

    try:
        return execute_owned_root_finalization_settlement(repository, jobs_root, run_id)["settlement"]
    except Exception as error:
        failure.seeded_root_settlement_execution_error = str(error)[:1000]
        # The attribute is only a routing hint. Both branches independently
        # reprove the persisted source and actual stop, never trust its payload.
        if not hasattr(error, "seeded_root_settlement_stopped"):
            raise
        current = repository.get_run_with_order(run_id)
        report = current["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD) if isinstance(current, dict) else None
        phase = report.get("phase") if isinstance(report, dict) else None
        if phase == "settled":
            return load_owned_root_finalization_settlement(repository, jobs_root, run_id)["settlement"]
        if phase == "settling" or (isinstance(current, dict) and ROOT_FINALIZATION_SETTLEMENT_FIELD not in current["run"]):
            return reconcile_stopped_root_settlement(repository, jobs_root, run_id)["reconciliation"]
        raise


def complete_seeded_root_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Own missing verification once, then finalize; callers cannot supply proof.

    Returns (Run, already_completed). Failed/unconfirmed opportunities and files
    remain consumed. Completed reads never regain an execution opportunity.
    """
    from dsnnml.service.tpe_seed_root_completion_verification import (
        ROOT_VERIFICATION_FIELD,
        execute_owned_root_completion_verification,
    )
    from dsnnml.service.tpe_seed_root_finalization import (
        ROOT_COMPLETION_FIELD,
        ROOT_FINALIZATION_FIELD,
    )
    from dsnnml.service.tpe_seed_root_finalization_settlement import (
        ROOT_FINALIZATION_SETTLEMENT_FIELD,
    )
    from dsnnml.service.tpe_seed_root_finalization_supervision import (
        execute_owned_root_finalization,
    )

    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_completion_dispatch_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root completion requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if ROOT_COMPLETION_FIELD in run:
        observed = execute_owned_root_finalization(repository, jobs_root, run_id, cancellation_token=token)
        return observed["run"], observed["already_completed"]
    if ROOT_FINALIZATION_FIELD in run or ROOT_FINALIZATION_SETTLEMENT_FIELD in run:
        raise ValueError("root finalization opportunity already consumed")
    _limit_deadline(token, run, bill_field=(ROOT_VERIFICATION_FIELD if ROOT_VERIFICATION_FIELD in run
                                          else ROOT_PUBLICATION_SETTLEMENT_FIELD))
    if ROOT_VERIFICATION_FIELD not in run:
        execute_owned_root_completion_verification(repository, jobs_root, run_id, cancellation_token=token)
    try:
        completed = execute_owned_root_finalization(repository, jobs_root, run_id, cancellation_token=token)
    except Exception as error:
        if hasattr(error, "seeded_root_finalization_stopped"):
            try:
                current = repository.get_run_with_order(run_id)
                current_run = current.get("run", {}) if isinstance(current, dict) else {}
                if current_run.get("status") == "running" and ROOT_COMPLETION_FIELD not in current_run:
                    # The worker is actually stopped. Bounded accounting must
                    # remain possible after user cancellation/worker timeout;
                    # it cannot restart execution or borrow an execution budget.
                    error.seeded_root_finalization_settlement = _close_failed_finalization(repository, jobs_root, run_id, error)
            except Exception as settlement_error:
                error.seeded_root_finalization_settlement_error = str(settlement_error)[:1000]
        raise
    return completed["run"], completed["already_completed"]
