"""Verified outer completion, owner-only commit and read-only completed reload.

Acceptance enriches a detached final card. The published root card and its
receipt remain immutable; the owner stores the derived card independently.
An observational proposal alone never authorizes success or bypasses revalidation.
"""

import copy
import hashlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dsnnml.service.acceptance import evaluate_acceptance, variable_units_from_bindings
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_delivery_audit import (
    _copy_evidence,
    audit_scope,
    historical_view_is_guarded,
    observe_historical_view,
    reuse_multi_finalization_read,
)
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_publication import (
    inspect_multi_publication_settlement,
    inspect_publication_settlement,
    load_published_multi_tpe_delivery,
    load_published_tpe_delivery,
)


def _digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def inspect_tpe_completion(repository, jobs_root, run_id, *, cancellation_token=None):
    """Derive acceptance from a currently published, settled running Run.

    This proposal is observational and cannot be supplied as a future commit
    token. A finalizer must revalidate current evidence and commit atomically.
    Algorithm completion and acceptance passing remain distinct outcomes.
    """
    return _inspect_completion(repository, jobs_root, run_id, cancellation_token=cancellation_token)


def inspect_multi_tpe_completion(repository, jobs_root, run_id, *, cancellation_token=None):
    """Internal vector-root proposal; not a transferable success authorization."""
    return _inspect_completion(repository, jobs_root, run_id, cancellation_token=cancellation_token, _multi=True)


@audit_scope
def _inspect_completion(repository, jobs_root, run_id, *, cancellation_token=None, completed=False,
                        finalization_original=None, _multi=False):
    binding_reader = inspect_multi_completion_binding if _multi else inspect_completion_binding
    bill_reader = inspect_multi_publication_settlement if _multi else inspect_publication_settlement
    def delivery_reader(*args, **kwargs):
        # Resolve again on final verification, preserving the original reader seam.
        return (load_published_multi_tpe_delivery if _multi else load_published_tpe_delivery)(*args, **kwargs)
    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_completion_evidence")

    check()
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    expected_status = "succeeded" if completed else "running"
    if finalization_original is not None:
        # Only the private, already-bound failure inspector uses this view.
        # Lower proof layers must see the actual terminal status replica,
        # while the proposal digest retains the original pre-close identity.
        if (completed or not isinstance(finalization_original, dict)
                or finalization_original.get("status") != "running"
                or run.get("status") not in {"failed", "canceled"}
                or any(not isinstance(run.get(key), str) or not run[key].strip()
                       for key in ("finished_at", "error"))
                or _bytes(run) != _bytes({**finalization_original, "status": run["status"],
                    "finished_at": run["finished_at"], "error": run["error"]})):
            raise ValueError("invalid closed finalization proof view")
        expected_status = run["status"]
    closed = binding_reader(repository, jobs_root, run_id, cancellation_token=cancellation_token) if completed else None
    bill = run.get("tpe_publication_settlement")
    publication = run.get("tpe_publication")
    if (run.get("job_id") != run_id or run.get("status") != expected_status
            or (not completed and "tpe_completion" in run)
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or not isinstance(publication, dict) or publication.get("phase") != "published"
            or not isinstance(bill, dict) or bill.get("version") != "tpe-publication-settlement-v1"
            or bill.get("phase") != "published" or bill.get("settlement_performed") is not True
            or bill.get("run_success_authorized") is not False):
        raise ValueError("completion requires a running Run with committed published settlement")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    root = Path(jobs_root).absolute() / run_id
    order = before["order"]
    context = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(order, root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)

    def inspect_bill():
        report = bill_reader(repository, request, order, mode="published",
                                                cancellation_token=cancellation_token)
        if _bytes({**report, "settlement_performed": True}) != _bytes(bill):
            raise ValueError("completion publication settlement differs from actual stopped evidence")

    inspect_bill()
    delivered = delivery_reader(repository, root.parent, run_id, cancellation_token=cancellation_token)
    delivery = _bytes(delivered.to_transport_dict())
    summary = copy.deepcopy(delivered.outputs.get("summary"))
    card_bytes = _read(root / "card.json")
    card = _decode(card_bytes)
    if not isinstance(summary, dict) or not isinstance(card, dict):
        raise ValueError("completion requires verified summary and published model card")
    check()
    acceptance = evaluate_acceptance(order.get("acceptance_criteria", []), summary, card,
        variable_units=variable_units_from_bindings(order.get("data_bindings")))
    check()
    final_card = {**copy.deepcopy(card), "acceptance": copy.deepcopy(acceptance)}
    final_summary = {**summary, "acceptance_status": acceptance["status"], "acceptance": copy.deepcopy(acceptance)}
    inspect_bill()
    if (_bytes(delivery_reader(repository, root.parent, run_id,
            cancellation_token=cancellation_token).to_transport_dict()) != delivery
            or _read(root / "card.json") != card_bytes):
        raise ValueError("completion delivery or model card changed during acceptance")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if completed and binding_reader(repository, jobs_root, run_id,
                                                cancellation_token=cancellation_token) != closed:
        raise ValueError("completion binding changed during full verification")
    check()
    original_authorities = authorities if closed is None else (
        authorities[:-1] + ({"order": order, "run": closed["before_run"]},))
    if finalization_original is not None:
        original_authorities = authorities[:-1] + ({"order": order, "run": finalization_original},)
    result = {"version": "tpe-completion-evidence-v1", "run_id": run_id,
              "order_sha256": _digest(order), "authority_sha256": _digest(original_authorities),
              "publication_sha256": _digest(publication), "settlement_sha256": _digest(bill),
              "published_card_sha256": hashlib.sha256(card_bytes).hexdigest(),
              "summary": final_summary, "acceptance": acceptance, "final_card": final_card,
              "charged_seconds": bill["charged_seconds"], "remaining_seconds": bill["remaining_seconds"],
              "reserved_epochs": bill["reserved_epochs"], "run_success_authorized": False}
    _bytes(result)  # Reject non-finite/non-JSON derived values before handoff.
    return result


def _final_run(entry):
    evidence = entry["evidence"]
    return {**copy.deepcopy(entry["before_run"]), "status": "succeeded", "finished_at": entry["finished_at"],
            "error": None, "summary": copy.deepcopy(evidence["summary"]),
            "acceptance": copy.deepcopy(evidence["acceptance"]),
            "acceptance_status": evidence["acceptance"]["status"], "tpe_completion": copy.deepcopy(entry),
            "tpe_finalization": copy.deepcopy(entry["finalization"])}


def _finalization_cost(run_id, before_run, phase, elapsed):
    bill = before_run["tpe_publication_settlement"]
    return dict(version="tpe-finalization-v1", phase=phase, run_id=run_id,
                before_run=copy.deepcopy(before_run), source_bill_sha256=_digest(bill),
                elapsed_seconds=elapsed, charged_seconds=bill["charged_seconds"] + elapsed,
                remaining_seconds=max(0., bill["remaining_seconds"] - elapsed),
                reserved_epochs=bill["reserved_epochs"], time_scope="through_final_evidence_check",
                run_success_authorized=False)


def _partial_finalization_files(root):
    directory = root / "tpe-completion"
    if not os.path.lexists(directory):
        return {}
    if directory.resolve(strict=True) != directory or not directory.is_dir():
        raise ValueError("partial finalization directory redirected")
    result = {}
    for path in sorted(directory.iterdir()):
        if path.name not in {"card.json", "entry.json", "run.json"}:
            raise ValueError("partial finalization contains an unbound file")
        result[path.name] = hashlib.sha256(_read(path)).hexdigest()
    return result


class _FinalizationReader:
    """Recheck live authorities per read, or within a full actual-state exit guard."""

    def __init__(self, repository, actual, frozen, token):
        self.repository = repository
        self.actual, self.frozen = _copy_evidence(actual), _copy_evidence(frozen)
        self.token = token

    def get_run_with_order(self, run_id):
        if historical_view_is_guarded(self):
            if self.token is not None:
                self.token.raise_if_requested("tpe_delivery_audit_snapshot")
        else:
            check_delivery_authorities(self.repository, self.actual, cancellation_token=self.token)
        for record in self.frozen:
            if record["run"]["job_id"] == run_id:
                return _copy_evidence(record)
        raise ValueError("finalization proof requested an unbound Run")


def inspect_selected_finalization_binding(root, record, authorities):
    """Bind original selected/recovered finalization closure, not retry permission.

    The dedicated finalizer sometimes supplies its exact terminal historical
    view without the finalization field. Accept only that projection or the
    actual final Run, both bound to canonical closed files and all ancestors.
    Callers must still reprove numerical publication and original stop costs.
    """
    from dsnnml.service.tpe_failure_completion import _final

    directory = root / "tpe-finalization-failure-completion"
    if root.resolve(strict=True) != root or directory.resolve(strict=True) != directory:
        raise ValueError("selected finalization closure is redirected")
    paths = (directory / "entry.json", directory / "run.json", root / "status.json")
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    if not isinstance(entry, dict):
        raise ValueError("selected finalization closure is missing")
    outcome = entry.get("terminal_status", "failed")
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
            "status_before_sha256", "finished_at", "error"}
    if outcome == "canceled":
        keys.add("terminal_status")
    before = entry.get("before_run")
    cost = before.get("tpe_finalization") if isinstance(before, dict) else None
    original = cost.get("before_run") if isinstance(cost, dict) else None
    proof = entry.get("evidence")
    if (outcome not in {"failed", "canceled"} or set(entry) != keys
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != root.name
            or not isinstance(original, dict) or original.get("status") != "running"
            or original.get("job_id") != root.name or original.get("internal_execution_contract") != CONTRACT
            or any(key in original for key in ("tpe_finalization", "tpe_completion"))
            or before != {**original, "tpe_finalization": cost} or cost.get("phase") != outcome
            or not isinstance(proof, dict) or not authorities or authorities[-1] != record
            or not isinstance(entry["error"], str) or not entry["error"].strip()
            or not isinstance(entry["finished_at"], str)
            or datetime.fromisoformat(entry["finished_at"]).tzinfo is None
            or entry["order_sha256"] != _digest(record["order"])
            or not isinstance(entry["status_before_sha256"], str) or len(entry["status_before_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in entry["status_before_sha256"])):
        raise ValueError("selected finalization lacks its original closure identity")
    bill = original.get("tpe_publication_settlement", {})
    selection = original.get("tpe_selection_settlement", {})
    recovered = "tpe_delivery_recovery" in original
    if recovered:
        from dsnnml.service.tpe_finalization_supervision import _stage_names

        if "supervision" not in cost:
            raise ValueError("recovered finalization requires original supervised stopped cost")
        _stage_names(original)
    elapsed = cost.get("elapsed_seconds")
    if (bill.get("phase") != "published" or bill.get("settlement_performed") is not True
            or (not recovered and (selection.get("phase") != "selected" or selection.get("settlement_performed") is not True))
            or not _seconds(elapsed) or not _seconds(bill.get("charged_seconds"))
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600
            or not isinstance(cost.get("error_type"), str) or not cost["error_type"]
            or len(cost["error_type"]) > 200 or (cost["error_type"] == "CancellationRequested") != (outcome == "canceled")
            or type(cost.get("files_may_exist")) is not bool):
        raise ValueError("selected finalization accounting is invalid")
    expected = _finalization_cost(root.name, original, outcome, elapsed)
    expected.update(error_type=cost["error_type"], files_may_exist=cost["files_may_exist"],
                    partial_files=_partial_finalization_files(root))
    if ("supervision" in cost or cost["error_type"] == "LinuxFinalizationInterrupted"
            or os.path.lexists(root / "tpe-finalization-start.json")):
        from dsnnml.service.tpe_finalization_supervision import inspect_finalization_cost_binding

        expected = inspect_finalization_cost_binding(root, record["order"], cost, authorities)
    final = _final(entry)
    projected = {**original, "status": outcome, "finished_at": entry["finished_at"], "error": entry["error"]}
    bound = (*authorities[:-1], {"order": record["order"], "run": before})
    publication_digest = proof.get("publication_evidence_sha256")
    evidence = dict(version="tpe-finalization-failure-evidence-v1", run_id=root.name, phase=outcome,
                    authority_sha256=_digest(bound), finalization_sha256=_digest(cost),
                    publication_evidence_sha256=publication_digest,
                    **{key: expected[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs")},
                    closure_authorized=False, recovery_authorized=False, run_success_authorized=False)
    if (cost != expected or cost["files_may_exist"] != os.path.lexists(root / "tpe-completion")
            or record["run"] not in (final, projected) or raw != [_bytes(entry), _bytes(final), _bytes(final)]
            or proof != evidence or not isinstance(publication_digest, str) or len(publication_digest) != 64
            or any(char not in "0123456789abcdef" for char in publication_digest)
            or [_read(path) for path in paths] != raw):
        raise ValueError("selected finalization closure changed its cost, files or ancestors")
    return copy.deepcopy(entry)


def _inspect_finalization_failure(repository, jobs_root, run_id, *, closed, cancellation_token=None, _multi=False):
    """Reprove a settled finalization failure without treating publication as failed."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("tpe_finalization_failure_observation")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    cost = run.get("tpe_finalization")
    phase = cost.get("phase") if isinstance(cost, dict) else None
    original = cost.get("before_run") if isinstance(cost, dict) else None
    if (phase not in {"failed", "canceled"} or not isinstance(original, dict)
            or original.get("status") != "running" or original.get("job_id") != run_id
            or original.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or any(key in original for key in ("tpe_finalization", "tpe_completion"))
            or "tpe_completion" in run or run.get("status") != (phase if closed else "running")):
        raise ValueError("finalization close requires its settled failed or canceled attempt")
    elapsed = cost.get("elapsed_seconds")
    bill = original.get("tpe_publication_settlement", {})
    if (not _seconds(elapsed) or not _seconds(bill.get("charged_seconds"))
            or not _seconds(bill.get("remaining_seconds")) or not 0 < bill["remaining_seconds"] <= 3600
            or not isinstance(cost.get("error_type"), str) or not cost["error_type"]
            or len(cost["error_type"]) > 200 or type(cost.get("files_may_exist")) is not bool
            or (cost["error_type"] == "CancellationRequested") != (phase == "canceled")):
        raise ValueError("finalization failure accounting is invalid")
    expected = _finalization_cost(run_id, original, phase, elapsed)
    expected.update(error_type=cost["error_type"], files_may_exist=cost["files_may_exist"],
                    partial_files=cost.get("partial_files"))
    root = Path(jobs_root).absolute() / run_id
    if ("supervision" in cost or cost["error_type"] == "LinuxFinalizationInterrupted"
            or os.path.lexists(root / "tpe-finalization-start.json")):
        from dsnnml.service.tpe_finalization_supervision import inspect_finalization_cost_binding

        if _multi:
            raise ValueError("Linux finalization stop accounting is single-target only")
        pinned = capture_delivery_authorities(repository, before, cancellation_token=token)
        expected = inspect_finalization_cost_binding(root, before["order"], cost, pinned, cancellation_token=token)
    if _bytes(cost) != _bytes(expected):
        raise ValueError("finalization failure accounting differs from its source budget")
    running = {**original, "tpe_finalization": cost}
    root = Path(jobs_root).absolute() / run_id
    if (not isinstance(cost.get("partial_files"), dict)
            or _partial_finalization_files(root) != cost["partial_files"]):
        raise ValueError("partial finalization bytes differ from settled failure")
    if closed:
        from dsnnml.service.tpe_failure_completion import _final

        entry = _decode(_read(root / "tpe-finalization-failure-completion/entry.json"))
        if entry.get("before_run") != running or _bytes(run) != _bytes(_final(entry)):
            raise ValueError("closed finalization differs from its committed failure binding")
    elif run != running:
        raise ValueError("finalization failure authority changed")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    replica = _decode(raw_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(raw_order) != before["order"] or not isinstance(replica, dict)
            or any(replica.get(key) != run.get(key) for key in keys)
            or (closed and replica != run)):
        raise ValueError("finalization failure lifecycle replica differs")
    # Lower recovery readers verify the terminal disk replica, including its
    # closure metadata. The evidence digest still uses the original identity.
    historical = ({**original, "status": phase, "finished_at": run["finished_at"], "error": run["error"]}
                  if closed else original)
    frozen = (*authorities[:-1], {"order": before["order"], "run": historical})
    reader = _FinalizationReader(repository, authorities, frozen, token)
    def inspect_history():
        return (_inspect_completion(reader, jobs_root, run_id, cancellation_token=token,
                                    finalization_original=original, _multi=_multi) if closed else
                (inspect_multi_tpe_completion if _multi else inspect_tpe_completion)(
                    reader, jobs_root, run_id, cancellation_token=token))

    evidence = (observe_historical_view(repository, jobs_root, run_id, reader, authorities, frozen,
                                       inspect_history, cancellation_token=token, _multi=_multi)
                if _multi or "tpe_selection_settlement" in original or "supervision" in cost else inspect_history())
    if bool(os.path.lexists(root / "tpe-completion")) != cost["files_may_exist"]:
        raise ValueError("partial finalization presence changed")
    if _partial_finalization_files(root) != cost["partial_files"]:
        raise ValueError("partial finalization changed during failure inspection")
    check_delivery_authorities(repository, authorities, cancellation_token=token)
    if _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status:
        raise ValueError("finalization lifecycle changed during failure inspection")
    if "supervision" in cost:
        inspect_finalization_cost_binding(root, before["order"], cost, authorities)
        check_delivery_authorities(repository, authorities)
    return dict(version="tpe-finalization-failure-evidence-v1", run_id=run_id, phase=phase,
                authority_sha256=_digest(authorities), finalization_sha256=_digest(cost),
                publication_evidence_sha256=_digest(evidence), charged_seconds=cost["charged_seconds"],
                remaining_seconds=cost["remaining_seconds"], reserved_epochs=cost["reserved_epochs"],
                closure_authorized=False, recovery_authorized=False, run_success_authorized=False)


@reuse_multi_finalization_read
def inspect_closed_multi_finalization_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove closed vector finalization costs and publication, never authorize retry."""
    return _inspect_finalization_failure(repository, jobs_root, run_id, closed=True,
                                         cancellation_token=cancellation_token, _multi=True)


def inspect_closed_tpe_finalization_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove selected/recovered scalar finalization; no execution grant."""
    run = repository.get_run_with_order(run_id)["run"]
    cost = run.get("tpe_finalization")
    recovered = ("tpe_delivery_recovery" in run and isinstance(cost, dict) and "supervision" in cost)
    if run.get("internal_execution_contract") != CONTRACT or not ("tpe_selection_settlement" in run or recovered):
        raise ValueError("scalar finalization source requires its original supervised selection or recovery")
    return _inspect_finalization_failure(repository, jobs_root, run_id, closed=True,
                                         cancellation_token=cancellation_token)


def close_multi_tpe_finalization_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close a proven vector finalization failure with all ancestors pinned."""
    return close_tpe_finalization_failure(repository, jobs_root, run_id, error=error,
                                          cancellation_token=cancellation_token, _multi=True)


def close_tpe_finalization_failure(repository, jobs_root, run_id, *, error, cancellation_token=None, _multi=False):
    """Close only a settled finalization outcome; unresolved hard exits stay fenced."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("tpe_finalization_close_entry")
    run = repository.get_run_with_order(run_id)["run"]
    phase = run.get("tpe_finalization", {}).get("phase")
    if phase not in {"failed", "canceled"}:
        raise ValueError("finalization has no settled stopped outcome")
    selected = not _multi and ("tpe_selection_settlement" in run or "supervision" in run["tpe_finalization"])

    def inspect_running(repo, root, key, *, cancellation_token=None):
        return _inspect_finalization_failure(repo, root, key, closed=False,
                                             cancellation_token=cancellation_token, _multi=_multi)

    def inspect_closed(repo, root, key, *, cancellation_token=None):
        return _inspect_finalization_failure(repo, root, key, closed=True,
                                             cancellation_token=cancellation_token, _multi=_multi)

    def capture(repo, before, *, cancellation_token=None):
        return capture_delivery_authorities(repo, before, cancellation_token=cancellation_token,
                                             _contract=MULTI_CONTRACT if _multi else CONTRACT)

    def check_partial():
        root = Path(jobs_root).absolute() / run_id
        cost = run["tpe_finalization"]
        if (_partial_finalization_files(root) != cost.get("partial_files")
                or bool(os.path.lexists(root / "tpe-completion")) != cost.get("files_may_exist")):
            raise ValueError("partial finalization changed before close commit")
        if selected:
            inspect_running(repository, jobs_root, run_id, cancellation_token=token)

    class FinalRecheck:
        def raise_if_requested(self, point):
            token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                check_partial()

    return _close_failure(repository, jobs_root, run_id, error=error,
        cancellation_token=FinalRecheck() if selected else token,
        directory_name="tpe-finalization-failure-completion", inspect_running=inspect_running,
        inspect_closed=inspect_closed, terminal_status=phase, precommit_check=check_partial, _capture=capture)


def inspect_multi_completion_binding(repository, jobs_root, run_id, *, cancellation_token=None):
    return inspect_completion_binding(repository, jobs_root, run_id, cancellation_token=cancellation_token, _multi=True)


def inspect_completion_binding(repository, jobs_root, run_id, *, cancellation_token=None, _multi=False):
    """Validate the committed lifecycle binding, not numerical delivery proof.

    Frozen-stage readers use this non-recursive check then independently verify
    their original evidence against the actual succeeded Run and repository.
    """
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_completion_binding")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    entry = run.get("tpe_completion")
    if (run.get("status") != "succeeded" or run.get("job_id") != run_id
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT) or not isinstance(entry, dict)
            or set(entry) != {"version", "run_id", "before_run", "evidence", "finished_at", "final_card_sha256", "finalization"}
            or entry["version"] != "tpe-completion-v2" or entry["run_id"] != run_id
            or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
            or "tpe_completion" in entry["before_run"] or not isinstance(entry["evidence"], dict)):
        raise ValueError("completed lifecycle lacks its protected completion binding")
    cost = entry["finalization"]
    bill = entry["before_run"].get("tpe_publication_settlement", {})
    elapsed = cost.get("elapsed_seconds") if isinstance(cost, dict) else None
    remaining = bill.get("remaining_seconds")
    if (not _seconds(elapsed) or not _seconds(remaining) or not 0 <= elapsed < remaining <= 3600
            or "tpe_finalization" in entry["before_run"]
            or _bytes(cost) != _bytes(_finalization_cost(run_id, entry["before_run"], "completed", elapsed))):
        raise ValueError("completed finalization accounting differs from its source budget")
    evidence = entry["evidence"]
    if (evidence.get("version") != "tpe-completion-evidence-v1" or evidence.get("run_id") != run_id
            or evidence.get("run_success_authorized") is not False
            or not all(isinstance(evidence.get(key), dict) for key in ("summary", "acceptance", "final_card"))
            or "status" not in evidence["acceptance"] or not isinstance(entry["finished_at"], str)):
        raise ValueError("completed lifecycle evidence is invalid")
    try:
        finished = datetime.fromisoformat(entry["finished_at"])
    except ValueError as error:
        raise ValueError("completion timestamp invalid") from error
    if finished.tzinfo is None or _bytes(run) != _bytes(_final_run(entry)):
        raise ValueError("completed Run differs from its committed lifecycle")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    original = authorities[:-1] + ({"order": before["order"], "run": entry["before_run"]},)
    if (evidence.get("authority_sha256") != _digest(original)
            or evidence.get("order_sha256") != _digest(before["order"])
            or evidence.get("publication_sha256") != _digest(run.get("tpe_publication"))
            or evidence.get("settlement_sha256") != _digest(run.get("tpe_publication_settlement"))):
        raise ValueError("completion authority or publication binding changed")
    root = Path(jobs_root).absolute() / run_id
    directory = root / "tpe-completion"
    if root.resolve(strict=True) != root or directory.resolve(strict=True) != directory:
        raise ValueError("completion workspace is redirected")
    paths = [directory / name for name in ("entry.json", "run.json", "card.json")]
    raw = [_read(path) for path in paths]
    card = _read(root / "card.json")
    if (raw != [_bytes(entry), _bytes(run), _bytes(evidence["final_card"])]
            or hashlib.sha256(raw[2]).hexdigest() != entry["final_card_sha256"]
            or hashlib.sha256(card).hexdigest() != evidence.get("published_card_sha256")):
        raise ValueError("completion files differ from committed evidence")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if [_read(path) for path in paths] != raw or _read(root / "card.json") != card:
        raise ValueError("completion files changed during inspection")
    return entry


@reuse_multi_finalization_read
def load_completed_multi_tpe_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Cover nested success reads with one full ancestry entry/exit guard.

    The existing validator still proves numerical delivery and completion.
    Unavailable optional scans fall back to that validator; no proof survives
    this read operation and no write or recovery claim borrows its guard.
    """
    return load_completed_tpe_run(repository, jobs_root, run_id, cancellation_token=cancellation_token, _multi=True)


@audit_scope
def load_completed_tpe_run(repository, jobs_root, run_id, *, cancellation_token=None, _multi=False):
    """Fully reload committed success; never repair files or dispatch work."""
    binding_reader = inspect_multi_completion_binding if _multi else inspect_completion_binding
    entry = binding_reader(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    evidence = _inspect_completion(repository, jobs_root, run_id, completed=True,
                                   cancellation_token=cancellation_token, _multi=_multi)
    if evidence != entry["evidence"] or binding_reader(repository, jobs_root, run_id,
            cancellation_token=cancellation_token) != entry:
        raise ValueError("completed Run differs from revalidated delivery and acceptance")
    return {"run": _final_run(entry), "evidence": evidence}


def complete_multi_tpe_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Internal vector-root finalizer; no public manager admission."""
    return complete_tpe_run(repository, jobs_root, run_id, cancellation_token=cancellation_token, _multi=True)


def complete_tpe_run(repository, jobs_root, run_id, *, cancellation_token=None, _multi=False):
    """Owner-only success commit; unconfirmed files are fenced, never promoted."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("tpe_finalization_start")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if isinstance(before, dict) and "tpe_completion" in before.get("run", {}):
        loader = load_completed_multi_tpe_run if _multi else load_completed_tpe_run
        return loader(repository, jobs_root, run_id,
                                      cancellation_token=token)["run"], True
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if "tpe_finalization" in run:
        raise ValueError("unconfirmed or consumed finalization requires owner reconciliation")
    bill = run.get("tpe_publication_settlement")
    remaining = bill.get("remaining_seconds") if isinstance(bill, dict) else None
    if not _seconds(remaining) or not 0 < remaining <= 3600:
        raise ValueError("completion requires finite positive publication remainder")
    token.seconds = remaining
    token.raise_if_requested("tpe_finalization_budget_binding")
    if (run.get("status") != "running" or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or bill.get("phase") != "published" or bill.get("settlement_performed") is not True):
        raise ValueError("finalization requires committed published settlement")
    root = Path(jobs_root).absolute() / run_id
    directory = root / "tpe-completion"
    if os.path.lexists(directory):
        raise ValueError("unconfirmed completion files require owner reconciliation")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    if root.resolve(strict=True) != root:
        raise ValueError("completion workspace is redirected")
    claim = dict(version="tpe-finalization-v1", phase="finalizing", run_id=run_id,
                 before_run=copy.deepcopy(run), source_bill_sha256=_digest(bill), run_success_authorized=False)
    claimed = (*authorities[:-1], {**before, "run": {**run, "tpe_finalization": claim}})
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed[-1]["run"])
        token.raise_if_requested("tpe_finalization_claim_commit")
    reader = _FinalizationReader(repository, claimed, authorities, token)
    try:
        inspector = inspect_multi_tpe_completion if _multi else inspect_tpe_completion

        def inspect():
            def read():
                return inspector(reader, jobs_root, run_id, cancellation_token=token)
            # Each invocation owns its full actual-state entry/exit guard.
            # Never share an observation across the card write below.
            return (observe_historical_view(repository, jobs_root, run_id, reader, claimed, authorities,
                                            read, cancellation_token=token) if _multi else read())

        evidence = inspect()
        if _digest(authorities) != evidence["authority_sha256"]:
            raise ValueError("completion authority changed before publication")
        token.raise_if_requested("tpe_completion_publish")
        directory.mkdir()
        _publish(directory / "card.json", evidence["final_card"])
        if inspect() != evidence:
            raise ValueError("completion evidence changed before success commit")
        token.raise_if_requested("tpe_completion_evidence_checked")
        cost = _finalization_cost(run_id, run, "completed", token.elapsed())
        entry = {"version": "tpe-completion-v2", "run_id": run_id, "before_run": run,
                 "evidence": evidence, "finalization": cost,
                 "finished_at": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                 "final_card_sha256": _digest(evidence["final_card"])}
        final = _final_run(entry)
        values = {"card.json": evidence["final_card"], "entry.json": entry, "run.json": final}
        for name in ("entry.json", "run.json"):
            token.raise_if_requested("tpe_completion_publish")
            _publish(directory / name, values[name])
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, claimed)
            token.raise_if_requested("tpe_completion_commit")
            repository._upsert_run(connection, final)
            if any(_read(directory / name) != _bytes(value) for name, value in values.items()):
                raise ValueError("completion files changed before transaction commit")
            token.raise_if_requested("tpe_completion_before_commit")
        return copy.deepcopy(final), False
    except Exception as error:
        from dsnnml.domain.cancellation import CancellationRequested

        try:
            cost = _finalization_cost(run_id, run,
                "canceled" if isinstance(error, CancellationRequested) else "failed", token.elapsed())
            cost.update(error_type=type(error).__name__, files_may_exist=os.path.lexists(directory),
                        partial_files=_partial_finalization_files(root))
            with repository._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                repository._assert_authority(connection, claimed)
                repository._upsert_run(connection, {**run, "tpe_finalization": cost})
            error.tpe_finalization = cost
        except Exception as settlement_error:
            error.tpe_finalization_error = str(settlement_error)[:1000]
        raise
