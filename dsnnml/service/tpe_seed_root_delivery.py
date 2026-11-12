"""Single-use root delivery selection reservation, without export permission."""

import copy
import hashlib
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_delivery_execution import _export_selected_seed
from dsnnml.service.tpe_seed_root_execution import _registered_root, inspect_seeded_root_result
from dsnnml.service.tpe_supervision import inspect_seeded_tpe_stopped

ROOT_DELIVERY_FIELD = "tpe_seed_root_delivery"


def _root_report(claim, limit, elapsed, phase, source=None, error_type=None):
    charged = claim["stopped"]["elapsed_seconds_upper_bound"]
    return {**claim, "phase": phase, "source": source,
        "verification_elapsed_seconds": elapsed, "charged_seconds": charged + elapsed,
        "remaining_seconds": max(0., limit - charged - elapsed),
        "reserved_epochs": source["terminal"]["reserved_epochs"] if source else None,
        "epoch_accounting_confirmed": source is not None, "settlement_performed": True,
        "time_scope": "training_supervisor_plus_reservation_before_persistence", "error_type": error_type}


def _stable_source(value):
    result = {k: copy.deepcopy(v) for k, v in value.items() if k != "verification_elapsed_seconds"}
    result["selection"].pop("verification_elapsed_seconds", None)
    return result


@reuse_seeded_evidence
def load_seeded_root_reservation(repository, jobs_root, run_id, *, cancellation_token=None):
    """Revalidate a committed reserved record without writing or exporting."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_reservation_read")
    current = copy.deepcopy(repository.get_run_with_order(run_id))
    run = current.get("run", {}) if isinstance(current, dict) else {}
    ready = run.get(ROOT_DELIVERY_FIELD)
    if (not isinstance(ready, dict) or ready.get("phase") != "reserved" or ready.get("run_id") != run_id
            or not _seconds(ready.get("remaining_seconds")) or not 0 < ready["remaining_seconds"] <= 3600):
        raise ValueError("root reservation requires committed reserved record and positive remaining time")
    token.seconds = ready["remaining_seconds"]
    token.raise_if_requested("root_reservation_remaining")
    frozen = {**current, "run": {k: v for k, v in run.items() if k != ROOT_DELIVERY_FIELD}}
    reader = _FrozenCompletionReader(repository, [current], [frozen], token)
    _registered_root(reader, jobs_root, run_id)
    source = ready.get("source")
    elapsed = ready.get("verification_elapsed_seconds")
    if (not isinstance(source, dict) or not isinstance(source.get("selection"), dict)
            or not _seconds(elapsed) or not _seconds(source.get("verification_elapsed_seconds"))
            or not _seconds(source["selection"].get("verification_elapsed_seconds"))
            or not source["selection"]["verification_elapsed_seconds"] <= source["verification_elapsed_seconds"] <= elapsed):
        raise ValueError("root reservation verification time evidence differs")
    proved = inspect_seeded_root_result(reader, jobs_root, run_id, cancellation_token=token)
    if _bytes(_stable_source(proved)) != _bytes(_stable_source(source)):
        raise ValueError("root reservation source differs from actual numerical evidence")
    compiled = prepare_seeded_tpe_order(current["order"], Path(jobs_root).absolute() / run_id, run_id)
    claim = dict(version="seeded-tpe-root-delivery-v1", run_id=run_id, phase="verifying",
                 stopped=proved["stopped"], delivery_authorized=False)
    expected = _root_report(claim, compiled["timeout_seconds"], elapsed, "reserved", source)
    if _bytes(ready) != _bytes(expected) or repository.get_run_with_order(run_id) != current:
        raise ValueError("root reservation budget or authority differs")
    token.raise_if_requested("root_reservation_return")
    return copy.deepcopy(ready)


def reserve_seeded_root_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Claim, independently prove and charge once; failures remain consumed.

    Time scope is the training supervisor plus this reservation up to its final
    check. Initial training dispatch preparation and receipt persistence tails
    are not represented as precisely measured lifecycle cost.
    """
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("seeded_root_delivery_start")
    current = repository.get_run_with_order(run_id)
    if isinstance(current, dict) and ROOT_DELIVERY_FIELD in current.get("run", {}):
        raise OrderConflictError("seeded root delivery opportunity already consumed")
    before = _registered_root(repository, jobs_root, run_id)
    root = Path(jobs_root).absolute() / run_id
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_seeded_tpe_stopped(request, before["order"])
    charged = stopped["elapsed_seconds_upper_bound"]
    remaining = compiled["timeout_seconds"] - charged
    if stopped["exitcode"] != 0 or stopped["timed_out"] or remaining <= 0:
        raise ValueError("root delivery requires successful owned training with remaining time")
    token.seconds = min(token.seconds, remaining)
    token.raise_if_requested("seeded_root_delivery_budget")
    claim = dict(version="seeded-tpe-root-delivery-v1", run_id=run_id, phase="verifying",
                 stopped=stopped, delivery_authorized=False)
    claimed = {**before, "run": {**before["run"], ROOT_DELIVERY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("seeded_root_delivery_claim_commit")
    reader = _FrozenCompletionReader(repository, [claimed], [before], token)

    def report(phase, source=None, error=None):
        return _root_report(claim, compiled["timeout_seconds"], token.elapsed(), phase,
                            source, type(error).__name__ if error else None)

    def commit(value, *, success=False):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, [claimed])
            if inspect_seeded_tpe_stopped(request, before["order"]) != stopped:
                raise ValueError("root training stop changed before reservation commit")
            repository._upsert_run(connection, {**before["run"], ROOT_DELIVERY_FIELD: value})
            if success:
                token.raise_if_requested("seeded_root_delivery_commit")

    try:
        source = inspect_seeded_root_result(reader, jobs_root, run_id, cancellation_token=token)
        if source["stopped"] != stopped:
            raise ValueError("root delivery source stop changed")
        token.raise_if_requested("seeded_root_delivery_verified")
        value = report("reserved", source)
        commit(value, success=True)
        return copy.deepcopy(value)
    except Exception as error:
        try:
            value = report("verification_canceled" if isinstance(error, CancellationRequested) else "verification_failed", error=error)
            commit(value)
            error.seeded_root_delivery = value
        except Exception as settlement_error:
            error.seeded_root_delivery_settlement_error = str(settlement_error)[:1000]
        raise


def execute_seeded_root_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Trusted worker export; requires later owned-stop settlement/publication."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_export_start")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    ready = before["run"].get(ROOT_DELIVERY_FIELD) if isinstance(before, dict) else None
    if not isinstance(ready, dict) or ready.get("phase") != "reserved":
        raise OrderConflictError("root export requires unused reserved delivery")
    if (not all(_seconds(ready.get(k)) for k in ("remaining_seconds", "charged_seconds"))
            or not 0 < ready["remaining_seconds"] <= 3600):
        raise ValueError("root export reservation has invalid budget")
    token.seconds = ready["remaining_seconds"]
    token.raise_if_requested("root_export_remaining")
    claim = {**ready, "phase": "executing"}
    claimed = {**before, "run": {**before["run"], ROOT_DELIVERY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("root_export_claim_commit")
    reader = _FrozenCompletionReader(repository, [claimed], [before], token)
    root = Path(jobs_root).absolute() / run_id / "seeded-tpe-delivery"
    created = False

    def verify():
        if load_seeded_root_reservation(reader, jobs_root, run_id, cancellation_token=token) != ready:
            raise ValueError("root export reservation changed")
        return ready["source"]["selection"]

    def finish(phase, artifacts=None, error=None):
        elapsed = token.elapsed()
        terminal = dict(version="seeded-tpe-root-export-v1", run_id=run_id, phase=phase,
            reservation_sha256=hashlib.sha256(_bytes(ready)).hexdigest(), execution_elapsed_seconds=elapsed,
            charged_seconds=ready["charged_seconds"] + elapsed,
            remaining_seconds=max(0., ready["remaining_seconds"] - elapsed), reserved_epochs=ready["reserved_epochs"],
            artifacts=artifacts or {}, error_type=type(error).__name__ if error else None, publication_authorized=False)
        if created:
            _publish(root / "terminal.json", terminal)
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, [claimed])
            repository._upsert_run(connection, {**before["run"], ROOT_DELIVERY_FIELD: {**ready, **terminal}})
            if error is None:
                token.raise_if_requested("root_export_terminal_commit")
        return terminal

    try:
        selected = verify()
        if root.resolve() != root:
            raise ValueError("root export directory redirected")
        root.mkdir(exist_ok=False)
        created = True
        _publish(root / "reservation.json", ready)
        compiled = prepare_seeded_tpe_order(before["order"], root.parent, run_id)
        compiled["context"].cancellation_token = token
        paths, artifacts = _export_selected_seed(compiled, root, selected, token, verify)
        return dict(terminal=finish("exported", artifacts), artifacts=paths,
                    export_performed=True, publication_performed=False)
    except Exception as error:
        try:
            finish("canceled" if isinstance(error, CancellationRequested) else "failed", error=error)
        except Exception as settlement_error:
            error.seeded_root_export_settlement_error = str(settlement_error)[:1000]
        raise
