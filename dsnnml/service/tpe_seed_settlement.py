"""Reconcile committed seeded execution with owned stop evidence, not delivery."""

import hashlib
import math

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import (
    SEED_RETRY_FIELD,
    capture_seeded_retry_chain,
    inspect_seeded_source_stop,
)
from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from dsnnml.service.tpe_seed_retry_supervision import _bound, inspect_seeded_retry_stopped

SETTLEMENT_FIELD = "tpe_seed_supervised_settlement"
DELIVERY_FIELD = "tpe_seed_delivery_reservation"
EXPORT_SETTLEMENT_FIELD = "tpe_seed_export_settlement"
PUBLICATION_FIELD = "tpe_seed_publication"
PUBLICATION_SETTLEMENT_FIELD = "tpe_seed_publication_settlement"


def settle_seeded_retry(repository, request, order, prepared, *, cancellation_token=None, interrupted=False,
                        _delivery_claim=None, _publication_claim=None, _read_only=False, _closed_status=None):
    """Revalidate committed evidence and persist an idempotent accounting report.

    No Run status transition, training or export. Missing terminal settlement
    requires explicit interrupted mode, never fallback from invalid evidence. Inspection
    cost is not a new execution allowance; this report never grants recovery.
    """
    if type(interrupted) is not bool or type(_read_only) is not bool:
        raise ValueError("seeded interruption mode must be boolean")
    if _closed_status is not None and (not _read_only or _closed_status not in {"failed", "canceled"}
            or (_closed_status != "failed" and (_delivery_claim is not None or _publication_claim is not None))):
        raise ValueError("closed seeded settlement requires read-only stopped inspection")
    root, binding = _bound(request, order, prepared)
    source_id, child_id = prepared["source_run_id"], prepared["child_run_id"]

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_retry_settlement")

    def records():
        check()
        return capture_seeded_retry_chain(repository, root.parent, source_id, child_id,
            cancellation_token=cancellation_token, _closed_status=_closed_status)

    observed = records()
    source, child = observed[-2:]
    allowed = {SEED_RETRY_FIELD, SETTLEMENT_FIELD}
    if _publication_claim is not None:
        expected_publication = dict(version="seeded-tpe-publication-v1", phase="publishing", run_id=child_id,
            source_bill_sha256=hashlib.sha256(_bytes(child["run"].get(EXPORT_SETTLEMENT_FIELD))).hexdigest(),
            run_success_authorized=False)
        absent_publication = isinstance(_publication_claim, dict) and _publication_claim.get("phase") == "preclaim_stopped"
        if absent_publication:
            expected_publication = {**expected_publication, "phase": "preclaim_stopped"}
        elif isinstance(_publication_claim, dict) and _publication_claim.get("phase") in {"failed", "canceled"}:
            fields = set(expected_publication) | {"publication_elapsed_seconds", "charged_seconds", "remaining_seconds",
                                                   "reserved_epochs", "artifacts_may_exist", "error_type"}
            if (set(_publication_claim) != fields or any(_publication_claim[k] != v
                    for k, v in expected_publication.items() if k != "phase")):
                raise ValueError("invalid seeded failed publication binding")
            expected_publication = _publication_claim
        if isinstance(_publication_claim, dict) and _publication_claim.get("phase") == "published":
            saved_publication = _decode(_read(root / "seeded-tpe-publication.json"))
            if (saved_publication != _publication_claim or any(_publication_claim.get(k) != v
                    for k, v in expected_publication.items() if k != "phase")):
                raise ValueError("invalid seeded published receipt")
            expected_publication = _publication_claim
            allowed.add(PUBLICATION_SETTLEMENT_FIELD)
        if (_publication_claim != expected_publication
                or (PUBLICATION_FIELD in child["run"] if absent_publication
                    else child["run"].get(PUBLICATION_FIELD) != expected_publication)
                or _publication_claim.get("run_success_authorized") is not False):
            raise ValueError("invalid seeded publication claim")
        allowed.add(PUBLICATION_FIELD)
        allowed.add(PUBLICATION_SETTLEMENT_FIELD)
    if _delivery_claim is not None:
        expected = dict(version="seeded-tpe-delivery-reservation-v1", phase="verifying",
                        run_id=child_id, delivery_authorized=False)
        if isinstance(_delivery_claim, dict) and _delivery_claim.get("phase") in {"reserved", "executing"}:
            fields = set(expected) | {"source", "selection", "verification_elapsed_seconds",
                                       "charged_seconds", "remaining_seconds", "reserved_epochs"}
            if (set(_delivery_claim) != fields or any(_delivery_claim[k] != v for k, v in expected.items() if k != "phase")
                    or _delivery_claim["source"] != child["run"].get(SETTLEMENT_FIELD)):
                raise ValueError("invalid seeded delivery execution claim")
            expected = _delivery_claim
            allowed.add(EXPORT_SETTLEMENT_FIELD)
        elif isinstance(_delivery_claim, dict) and _delivery_claim.get("phase") in {"exported", "failed", "canceled"}:
            reserved = _decode(_read(root / "seeded-tpe-delivery/reservation.json"))
            exported = _decode(_read(root / "seeded-tpe-delivery/terminal.json"))
            if (not isinstance(reserved, dict) or not isinstance(exported, dict)
                    or reserved.get("phase") != "reserved" or reserved.get("run_id") != child_id
                    or reserved.get("source") != child["run"].get(SETTLEMENT_FIELD)
                    or exported.get("version") != "seeded-tpe-export-terminal-v1"
                    or exported.get("run_id") != child_id or _delivery_claim != {**reserved, **exported}):
                raise ValueError("invalid seeded committed delivery claim")
            expected = _delivery_claim
            allowed.add(EXPORT_SETTLEMENT_FIELD)
        if (_delivery_claim != expected or child["run"].get(DELIVERY_FIELD) != expected
                or _delivery_claim.get("delivery_authorized") is not False):
            raise ValueError("invalid seeded delivery verification claim")
        allowed.add(DELIVERY_FIELD)
    if (child["order"] != order
            or (source["run"]["attempt"] == 1 and any(k.startswith("tpe_") for k in source["run"]))
            or {k for k in child["run"] if k.startswith("tpe_")}
                - allowed):
        raise ValueError("unsupported seeded settlement ancestry")
    terminal = child["run"].get(SEED_RETRY_FIELD)
    changed = {"phase", "charged_seconds", "remaining_seconds", "reserved_epochs"}
    added = {"execution_elapsed_seconds", "journal", "delivery_performed", "error_type"}
    if interrupted:
        if terminal not in (prepared, {**prepared, "phase": "executing"}):
            raise ValueError("seeded interruption requires exact uncommitted preparation/claim")
    elif (not isinstance(terminal, dict) or set(terminal) != set(prepared) | added
            or any(terminal[k] != v for k, v in prepared.items() if k not in changed)
            or terminal["phase"] not in {"trials_completed", "execution_failed", "execution_canceled"}
            or terminal["delivery_performed"] is not False):
        raise ValueError("seeded settlement requires committed execution terminal")
    plan = prepared["plan"]
    def source_proof():
        return inspect_seeded_source_stop(repository, root.parent, source_id,
                                         cancellation_token=cancellation_token)
    source_stopped = source_proof()
    numerical_source = source_stopped.get("numerical_source_run_id", source_id)
    compiled_source = prepare_seeded_tpe_order(order, root.parent / numerical_source, numerical_source)
    compiled = prepare_seeded_tpe_order(order, root, child_id)
    for value in (compiled_source, compiled):
        value["context"].cancellation_token = cancellation_token
    inherited_replay = source_stopped.get("inherited_replay_reserved_epochs", 0)
    source_charged = (source_stopped["elapsed_seconds_upper_bound"] if source["run"]["attempt"] == 1
                      else source_stopped["charged_seconds"])
    stopped = inspect_seeded_retry_stopped(request, order, prepared)
    original, search = open_seeded_search(compiled_source), open_seeded_search(compiled)

    def source_cost():
        return inspect_seed_replay_cost(original,
            lambda journal, seed: seeded_candidate_context(compiled_source, journal, seed),
            cancellation_token=cancellation_token, inherited_replay_reserved_epochs=inherited_replay)

    def target_snapshot():
        check()
        return search.verify(lambda journal, seed: seeded_candidate_context(compiled, journal, seed))

    def pending_pin(snapshot):
        if snapshot["decision"]["status"] != "resume_pending":
            return None
        journal = search._candidate(snapshot["state"]["history"], snapshot["completed_reserved_epochs"])
        return journal.read()["sha256"] if journal._storage.directory.exists() else None

    def target_cost():
        return inspect_seed_replay_cost(search,
            lambda journal, seed: seeded_candidate_context(compiled, journal, seed),
            cancellation_token=cancellation_token, inherited_replay_reserved_epochs=inherited_replay)

    if (plan["identity"] != original._storage.identity or plan["identity"] != search._storage.identity
            or source_stopped != plan["authority"]["stopped"] or source_cost() != plan["cost"]
            or plan["authority"]["source_run_id"] != source_id
            or plan["authority"]["child_run_id"] != child_id
            or plan["authority"]["order_fingerprint"] != compiled["order_fingerprint"]):
        raise ValueError("seeded settlement source differs from prepared plan")
    snapshot = target_snapshot()
    pending = pending_pin(snapshot)
    inherited = original.read()
    prefix = root / "tpe/journal" / f"{inherited['state']['revision']:04d}.json"
    extra = plan["cost"]["replay_reserved_epochs"]
    reserved = snapshot["reserved_epochs"] + extra
    if ((not interrupted and (snapshot != terminal["journal"]
            or type(terminal["reserved_epochs"]) is not int or terminal["reserved_epochs"] != reserved))
            or hashlib.sha256(_read(prefix)).hexdigest() != inherited["sha256"]
            or prepared["import"]["search_sha256"] != inherited["sha256"]
            or reserved > compiled["max_reserved_epochs"]
            or prepared["reserved_epochs"] != plan["cost"]["planned_reserved_epochs"]):
        raise ValueError("seeded terminal journal or cumulative budget differs")
    if interrupted and terminal["phase"] == "prepared":
        if snapshot != inherited or target_cost() != plan["cost"]:
            raise ValueError("unclaimed seeded retry changed imported progress")
    for item, keys in ((prepared, ("charged_seconds", "remaining_seconds", "verification_elapsed_seconds",
                                  "preparation_elapsed_seconds")),
                       (terminal, () if interrupted else
                        ("charged_seconds", "remaining_seconds", "execution_elapsed_seconds"))):
        if not all(_seconds(item[k]) for k in keys):
            raise ValueError("invalid seeded settlement time")
    elapsed = None if interrupted else terminal["execution_elapsed_seconds"]
    upper = stopped["elapsed_seconds_upper_bound"]
    if (not math.isclose(prepared["charged_seconds"], source_charged
            + prepared["verification_elapsed_seconds"] + prepared["preparation_elapsed_seconds"], abs_tol=1e-9)
            or not math.isclose(prepared["charged_seconds"] + prepared["remaining_seconds"],
                                compiled["timeout_seconds"], abs_tol=1e-9)
            or (not interrupted and (terminal["charged_seconds"] != prepared["charged_seconds"] + elapsed
            or terminal["remaining_seconds"] != max(0., prepared["remaining_seconds"] - elapsed)
            or upper < elapsed))):
        raise ValueError("seeded execution and supervised time disagree")
    if interrupted:
        phase = "preclaim_stopped" if terminal["phase"] == "prepared" else "execution_interrupted"
    elif terminal["phase"] == "trials_completed":
        if (snapshot["decision"]["status"] != "complete" or terminal["error_type"] is not None
                or stopped["timed_out"] or stopped["exitcode"] != 0 or upper >= prepared["remaining_seconds"]):
            raise ValueError("seeded completion conflicts with process outcome or budget")
    elif not isinstance(terminal["error_type"], str) or not 1 <= len(terminal["error_type"]) <= 128:
        raise ValueError("seeded failed terminal has no bounded error type")
    if not interrupted:
        phase = terminal["phase"]
    report = dict(version="seeded-tpe-supervised-settlement-v1", source_run_id=source_id, child_run_id=child_id,
                  identity=plan["identity"], phase=phase, prepared_sha256=binding["prepared_sha256"],
                  terminal_sha256=None if interrupted else hashlib.sha256(_bytes(terminal)).hexdigest(),
                  claim_sha256=hashlib.sha256(_bytes(terminal)).hexdigest() if interrupted else None,
                  stopped_receipt_sha256=stopped["receipt_sha256"], journal_sha256=snapshot["sha256"],
                  pending_seed_journal_sha256=pending,
                  execution_seconds_observed=elapsed, execution_seconds_upper_bound=upper,
                  charged_seconds=prepared["charged_seconds"] + upper,
                  remaining_seconds=max(0., prepared["remaining_seconds"] - upper),
                  reserved_epochs=reserved, settlement_performed=True,
                  recovery_authorized=False, delivery_performed=False)
    if (records() != observed or target_snapshot() != snapshot or pending_pin(snapshot) != pending
            or (interrupted and terminal["phase"] == "prepared" and target_cost() != plan["cost"])
            or source_cost() != plan["cost"]
            or source_proof() != source_stopped
            or inspect_seeded_retry_stopped(request, order, prepared) != stopped):
        raise ValueError("seeded settlement evidence changed during inspection")
    saved = child["run"].get(SETTLEMENT_FIELD)
    if saved is not None and saved != report:
        raise ValueError("seeded settlement differs from protected report")
    check()
    if _read_only:
        if saved != report:
            raise ValueError("read-only seeded inspection requires committed settlement")
        return report
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, observed)
        if saved is None:
            repository._upsert_run(connection, {**child["run"], SETTLEMENT_FIELD: report})
        check()
    return report
