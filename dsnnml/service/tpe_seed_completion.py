"""Bounded completion evidence, protected finalization and historical reload."""

import copy
import hashlib
import re
from datetime import datetime
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.service.acceptance import evaluate_acceptance, variable_units_from_bindings
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_publication_inspection import load_published_seeded_delivery
from dsnnml.service.tpe_seed_publication_settlement import settle_seeded_publication
from dsnnml.service.tpe_seed_settlement import (
    EXPORT_SETTLEMENT_FIELD,
    PUBLICATION_FIELD,
    PUBLICATION_SETTLEMENT_FIELD,
)

COMPLETION_FIELD = "tpe_seed_completion"
VERIFICATION_FIELD = "tpe_seed_completion_verification"
FINALIZATION_FIELD = "tpe_seed_finalization"


def _digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _limit_deadline(deadline, run, *, bill_field=PUBLICATION_SETTLEMENT_FIELD):
    """Tighten the existing clock, never restart it after repository reads.

    For historical reads this is an observation ceiling, not renewed execution
    credit. Nested proofs retain their caller's deadline through token chaining.
    """
    bill = run.get(bill_field)
    remaining = bill.get("remaining_seconds") if isinstance(bill, dict) else None
    if not _seconds(remaining) or not 0 < remaining <= 3600:
        raise ValueError("seeded completion requires finite positive publication remainder")
    deadline.seconds = min(deadline.seconds, remaining)
    deadline.raise_if_requested("seeded_completion_budget_binding")


@audit_scope
def inspect_seeded_completion(repository, jobs_root, run_id, *, cancellation_token=None):
    """Derive detached acceptance/card evidence; no writes or success admission.

    The caller cannot commit this observation as a bearer authorization. An owner
    must independently revalidate current records and files at finalization.
    """
    cancellation_token = _Deadline(3600, cancellation_token)
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_completion_evidence")
    check()
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    _limit_deadline(cancellation_token, run)
    bill = run.get(PUBLICATION_SETTLEMENT_FIELD)
    publication = run.get(PUBLICATION_FIELD)
    if (run.get("job_id") != run_id or run.get("status") != "running"
            or run.get("internal_execution_contract") != SEEDED_CONTRACT or COMPLETION_FIELD in run
            or not isinstance(bill, dict) or bill.get("phase") != "published"
            or bill.get("settlement_performed") is not True or bill.get("run_success_authorized") is not False
            or not isinstance(publication, dict) or publication.get("phase") != "published"):
        raise ValueError("seeded completion requires running committed and settled publication")
    root = Path(jobs_root).absolute() / run_id
    def authorities():
        return capture_seeded_retry_chain(repository, root.parent, run["source_job_id"], run_id,
            cancellation_token=cancellation_token, _contract=SEEDED_CONTRACT)
    observed = authorities()
    if observed[-1] != before:
        raise ValueError("seeded completion authority changed")
    order = before["order"]
    context = prepare_seeded_tpe_order(order, root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    def verify_bill():
        actual = settle_seeded_publication(repository, request, order, run.get(EXPORT_SETTLEMENT_FIELD),
            cancellation_token=cancellation_token, _read_only=True)
        if actual != bill:
            raise ValueError("seeded completion publication bill differs from owned evidence")
    verify_bill()
    delivered = load_published_seeded_delivery(repository, root.parent, run_id, cancellation_token=cancellation_token)
    delivery = _bytes(delivered.to_transport_dict())
    summary = copy.deepcopy(delivered.outputs.get("summary"))
    raw_card = _read(root / "card.json")
    card = _decode(raw_card)
    if not isinstance(summary, dict) or not isinstance(card, dict):
        raise ValueError("seeded completion requires published metrics and model card")
    check()
    acceptance = evaluate_acceptance(order.get("acceptance_criteria", []), summary, card,
        variable_units=variable_units_from_bindings(order.get("data_bindings")))
    evidence = dict(version="seeded-tpe-completion-evidence-v1", run_id=run_id,
        order_sha256=_digest(order), authority_sha256=_digest(observed),
        publication_sha256=_digest(publication), settlement_sha256=_digest(bill),
        published_card_sha256=hashlib.sha256(raw_card).hexdigest(), delivery_sha256=hashlib.sha256(delivery).hexdigest(),
        summary={**summary, "acceptance_status": acceptance["status"], "acceptance": copy.deepcopy(acceptance)},
        acceptance=copy.deepcopy(acceptance), final_card={**copy.deepcopy(card), "acceptance": copy.deepcopy(acceptance)},
        charged_seconds=bill["charged_seconds"], remaining_seconds=bill["remaining_seconds"],
        reserved_epochs=bill["reserved_epochs"], run_success_authorized=False)
    _bytes(evidence)
    verify_bill()
    if (_bytes(load_published_seeded_delivery(repository, root.parent, run_id,
            cancellation_token=cancellation_token).to_transport_dict()) != delivery
            or _read(root / "card.json") != raw_card or authorities() != observed):
        raise ValueError("seeded completion evidence changed during acceptance")
    check()
    return evidence


def _final_run(entry):
    evidence = entry["evidence"]
    return {**copy.deepcopy(entry["before_run"]), "status": "succeeded", "finished_at": entry["finished_at"],
        "error": None, "summary": copy.deepcopy(evidence["summary"]), "acceptance": copy.deepcopy(evidence["acceptance"]),
        "acceptance_status": evidence["acceptance"]["status"], COMPLETION_FIELD: copy.deepcopy(entry),
        FINALIZATION_FIELD: copy.deepcopy(entry["finalization"])}


def _completion_binding(repository, jobs_root, run_id, cancellation_token):
    """Structural committed binding only; callers must still revalidate numerics."""
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("seeded_completion_binding")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("seeded completion requires safe Run id")
    current = copy.deepcopy(repository.get_run_with_order(run_id))
    run = current.get("run", {}) if isinstance(current, dict) else {}
    entry = run.get(COMPLETION_FIELD)
    if (run.get("job_id") != run_id or run.get("status") != "succeeded"
            or run.get("internal_execution_contract") != SEEDED_CONTRACT or not isinstance(entry, dict)
            or set(entry) != {"version", "run_id", "before_run", "evidence", "finished_at", "final_card_sha256", "finalization"}
            or entry["version"] != "seeded-tpe-completion-v2" or entry["run_id"] != run_id
            or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
            or entry["before_run"].get("job_id") != run_id or COMPLETION_FIELD in entry["before_run"]
            or not isinstance(entry["evidence"], dict)):
        raise ValueError("seeded completed Run lacks protected completion binding")
    evidence = entry["evidence"]
    if (evidence.get("version") != "seeded-tpe-completion-evidence-v1" or evidence.get("run_id") != run_id
            or evidence.get("run_success_authorized") is not False
            or not all(isinstance(evidence.get(k), dict) for k in ("summary", "acceptance", "final_card"))
            or "status" not in evidence["acceptance"] or not isinstance(entry["finished_at"], str)):
        raise ValueError("seeded completed evidence is invalid")
    try:
        finished = datetime.fromisoformat(entry["finished_at"])
    except ValueError as error:
        raise ValueError("seeded completion timestamp invalid") from error
    if finished.tzinfo is None or _bytes(run) != _bytes(_final_run(entry)):
        raise ValueError("seeded completed Run differs from its committed lifecycle")
    actual = list(capture_delivery_authorities(repository, current, _contract=SEEDED_CONTRACT,
                                               cancellation_token=cancellation_token))
    original_run = entry["before_run"]
    if entry["version"] == "seeded-tpe-completion-v2":
        from dsnnml.service.tpe_seed_finalization import _finalization_report

        cost = entry["finalization"]
        bill = original_run.get(VERIFICATION_FIELD)
        if (not isinstance(cost, dict) or not isinstance(bill, dict) or bill.get("phase") != "verified"
                or FINALIZATION_FIELD in original_run or not _seconds(cost.get("elapsed_seconds"))
                or cost["elapsed_seconds"] >= bill["remaining_seconds"]
                or _digest(cost) != _digest(_finalization_report(run_id, bill, "completed", cost["elapsed_seconds"]))):
            raise ValueError("seeded finalization accounting differs")
        original_run = {k: v for k, v in original_run.items() if k != VERIFICATION_FIELD}
    frozen = [*actual[:-1], {"order": current["order"], "run": original_run}]
    if (len(actual) < 2 or evidence.get("authority_sha256") != _digest(frozen)
            or evidence.get("order_sha256") != _digest(current["order"])
            or evidence.get("publication_sha256") != _digest(run.get(PUBLICATION_FIELD))
            or evidence.get("settlement_sha256") != _digest(run.get(PUBLICATION_SETTLEMENT_FIELD))):
        raise ValueError("seeded completion authority or publication changed")
    root = Path(jobs_root).absolute() / run_id
    directory = root / "seeded-tpe-completion"
    if (plain_path(io_path(root).resolve(strict=True)) != root
            or plain_path(io_path(directory).resolve(strict=True)) != directory):
        raise ValueError("seeded completion files redirected")
    paths = [directory / name for name in ("entry.json", "run.json", "card.json")]
    raw = [_read(path) for path in paths]
    card = _read(root / "card.json")
    if (raw != [_bytes(entry), _bytes(run), _bytes(evidence["final_card"])]
            or hashlib.sha256(raw[2]).hexdigest() != entry["final_card_sha256"]
            or hashlib.sha256(card).hexdigest() != evidence.get("published_card_sha256")):
        raise ValueError("seeded completion files differ from committed evidence")
    if (any(repository.get_run_with_order(item["run"]["job_id"]) != item for item in actual)
            or [_read(path) for path in paths] != raw or _read(root / "card.json") != card):
        raise ValueError("seeded completion binding changed during inspection")
    return entry, actual, frozen


class _FrozenCompletionReader:
    """Private read-only historical adapter, never a writable/execution repository.

    Every read fences the *actual* committed records before returning the frozen
    pre-completion evidence. It cannot create a claim or launch an owned worker.
    """
    def __init__(self, repository, actual, frozen, cancellation_token):
        self.repository, self.actual, self.frozen = repository, copy.deepcopy(actual), copy.deepcopy(frozen)
        self.cancellation_token = cancellation_token

    def historical_root_status(self, run_id):
        """Delegate only within private read-only adapters, never a live repository."""
        self.get_run_with_order(run_id)
        if isinstance(self.repository, _FrozenCompletionReader):
            return self.repository.historical_root_status(run_id)
        return None

    def get_run_with_order(self, run_id):
        view = _FrozenCompletionReader._checked_view(self)
        for item in view:
            if item["run"]["job_id"] == run_id:
                return copy.deepcopy(item)
        raise ValueError("seeded completed proof requested an unbound Run")

    def _checked_view(self):
        """Revalidate every layer once per read, never retain a live-record cache."""
        if self.cancellation_token is not None:
            self.cancellation_token.raise_if_requested("seeded_completed_evidence_read")
        read = self.repository.get_run_with_order
        if (self.actual and isinstance(self.repository, _FrozenCompletionReader)
                and getattr(read, "__func__", None) is _FrozenCompletionReader.get_run_with_order):
            # Preserve each inner authority-to-history mapping. Only our own
            # read implementation can share its checked view in this call;
            # custom readers must execute their own validation for each read.
            view = _FrozenCompletionReader._checked_view(self.repository)

            def read(run_id):
                for entry in view:
                    if entry["run"]["job_id"] == run_id:
                        return entry
                raise ValueError("seeded completed proof requested an unbound Run")

        for item in self.actual:
            if self.cancellation_token is not None:
                self.cancellation_token.raise_if_requested("seeded_completed_evidence_read")
            if read(item["run"]["job_id"]) != item:
                raise ValueError("seeded completed authority changed during historical proof")
        if self.cancellation_token is not None:
            self.cancellation_token.raise_if_requested("seeded_completed_evidence_read")
        return self.frozen


@audit_scope
def load_completed_seeded_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Fully prove committed completion; no repairs, ledger writes or execution."""
    cancellation_token = _Deadline(3600, cancellation_token)
    entry, actual, frozen = _completion_binding(repository, jobs_root, run_id, cancellation_token)
    _limit_deadline(cancellation_token, actual[-1]["run"])
    reader = _FrozenCompletionReader(repository, actual, frozen, cancellation_token)
    evidence = inspect_seeded_completion(reader, jobs_root, run_id, cancellation_token=cancellation_token)
    if entry["version"] == "seeded-tpe-completion-v2":
        from dsnnml.service.tpe_seed_completion_verification import (
            inspect_seeded_completion_verification,
        )

        verified_state = [*actual[:-1], {"order": actual[-1]["order"], "run": entry["before_run"]}]
        verified_reader = _FrozenCompletionReader(repository, actual, verified_state, cancellation_token)
        verified = inspect_seeded_completion_verification(verified_reader, jobs_root, run_id, cancellation_token=cancellation_token)
        if verified["evidence"] != evidence or verified["settlement"] != entry["before_run"][VERIFICATION_FIELD]:
            raise ValueError("seeded completed verification ledger changed")
    if (evidence != entry["evidence"]
            or _completion_binding(repository, jobs_root, run_id, cancellation_token) != (entry, actual, frozen)):
        raise ValueError("seeded completed delivery or acceptance differs from committed evidence")
    cancellation_token.raise_if_requested("seeded_completed_reload_return")
    return {"run": copy.deepcopy(actual[-1]["run"]), "evidence": evidence}


def complete_seeded_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Run owned verification once, then protected finalization; no direct bypass.

    Returns (Run, already_completed). Orphaned files are fenced, never promoted
    or deleted automatically. The caller cannot supply precomputed evidence.
    """
    cancellation_token = _Deadline(3600, cancellation_token)
    cancellation_token.raise_if_requested("seeded_completion_start")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    _limit_deadline(cancellation_token, before.get("run", {}) if isinstance(before, dict) else {})
    if isinstance(before, dict) and COMPLETION_FIELD in before.get("run", {}):
        return load_completed_seeded_run(repository, jobs_root, run_id,
                                         cancellation_token=cancellation_token)["run"], True
    from dsnnml.service.tpe_seed_completion_verification import (
        execute_owned_seeded_completion_verification,
    )
    from dsnnml.service.tpe_seed_finalization import finalize_verified_seeded_run

    if VERIFICATION_FIELD not in before["run"]:
        execute_owned_seeded_completion_verification(repository, jobs_root, run_id,
            cancellation_token=cancellation_token)
    return finalize_verified_seeded_run(repository, jobs_root, run_id,
        cancellation_token=cancellation_token)
