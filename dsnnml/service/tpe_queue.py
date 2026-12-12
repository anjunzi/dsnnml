"""Owner-only pending transition; replay repairs replicas, never redispatches."""

import copy
import hashlib
import os
from datetime import datetime
from datetime import timezone
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    SEEDED_CONTRACT,
    prepare_multi_tpe_order,
    prepare_seeded_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_seed_authority import require_seeded_training_ancestors


def _digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _final(entry):
    before = entry["before_run"]
    if entry["start"]:
        return {**before, "status": "running", "started_at": entry["at"]}
    return {**before, "status": "canceled", "finished_at": entry["at"],
            "cancel_reason": entry["reason"], "error": "canceled before execution"}


def transition_queued_tpe_run(repository, jobs_root, run_id, *, start, reason="", cancellation_token=None):
    """Commit pending→running/canceled once; only a new start grants dispatch.

    An interrupted committed start is not automatically relaunched. The caller
    must coordinate it separately. No training, budget claim or worker runs here.
    """
    return _transition(repository, jobs_root, run_id, start=start, reason=reason,
                       cancellation_token=cancellation_token, contract=CONTRACT, compiler=prepare_tpe_order)


def transition_queued_seeded_root(repository, jobs_root, run_id, *, start, reason="", cancellation_token=None):
    """Root-only seeded queue transition; retry admission is not enabled here."""
    return _transition(repository, jobs_root, run_id, start=start, reason=reason,
                       cancellation_token=cancellation_token, contract=SEEDED_CONTRACT,
                       compiler=prepare_seeded_tpe_order, root_only=True)


def transition_queued_multi_root(repository, jobs_root, run_id, *, start, reason="", cancellation_token=None):
    """Internal vector root transition, not manager admission or retry approval."""
    return _transition(repository, jobs_root, run_id, start=start, reason=reason,
                       cancellation_token=cancellation_token, contract=MULTI_CONTRACT,
                       compiler=prepare_multi_tpe_order, root_only=True)


def transition_queued_seeded_retry(repository, jobs_root, run_id, *, start, reason="", cancellation_token=None):
    """Queue a training descendant once, not certify its recoverable state.

    The owning retry lifecycle must still verify stopped source evidence,
    numerical progress and cumulative budgets before any training. This entry
    uses the existing dedicated JobManager dispatch path.
    """
    return _transition(repository, jobs_root, run_id, start=start, reason=reason,
                       cancellation_token=cancellation_token, contract=SEEDED_CONTRACT,
                       compiler=prepare_seeded_tpe_order, retry_only=True)


def prepare_queued_seeded_retry(repository, jobs_root, run_id, *, cancellation_token=None):
    """Materialize one registered pending child without dispatch or state writes.

    Only the same pinned preparation can fill missing replicas after interruption.
    An unknown existing directory or changed ancestry requires coordination.
    """
    return _prepare_queued_retry(repository, jobs_root, run_id, cancellation_token=cancellation_token,
        contract=SEEDED_CONTRACT, compiler=prepare_seeded_tpe_order, prefix="seeded")


def transition_queued_multi_retry(repository, jobs_root, run_id, *, start, reason="", cancellation_token=None):
    """One vector descendant dispatch decision, bound to every failed ancestor."""
    return _transition(repository, jobs_root, run_id, start=start, reason=reason,
        cancellation_token=cancellation_token, contract=MULTI_CONTRACT, compiler=prepare_multi_tpe_order, retry_only=True)


def prepare_queued_multi_retry(repository, jobs_root, run_id, *, cancellation_token=None):
    """Materialize a registered vector descendant; no numerical recovery approval."""
    return _prepare_queued_retry(repository, jobs_root, run_id, cancellation_token=cancellation_token,
        contract=MULTI_CONTRACT, compiler=prepare_multi_tpe_order, prefix="multi")


def _require_queue_ancestors(authorities, contract):
    if contract == MULTI_CONTRACT:
        if len(authorities) < 2:
            raise ValueError("vector retry queue requires a descendant")
        # capture_delivery_authorities already pins the full contiguous failed
        # lineage. Only the supervised verifier can approve numerical recovery.
    elif contract == SEEDED_CONTRACT:
        require_seeded_training_ancestors(authorities, allow_preparation=True, allow_delivery=True)
    else:
        raise ValueError("unsupported descendant queue contract")


def _workspace_intent(prefix, authorities):
    before = authorities[-1]
    return dict(version=prefix + "-tpe-queue-workspace-v1", run_id=before["run"]["job_id"],
                authority_sha256=_digest(authorities), order_sha256=_digest(before["order"]),
                pending_run_sha256=_digest(before["run"]))


def _require_multi_workspace(root, authorities):
    """A queue decision must consume the original prepared pending ancestry.

    Replays supply the pending snapshot from their immutable transition receipt,
    never a newly captured running/canceled child or a newly adopted ancestor.
    This is ownership binding, not numerical recovery or budget approval.
    """
    expected = _bytes(_workspace_intent("multi", authorities))
    try:
        actual = _read(root / "queue-workspace.json")
    except OSError as exc:
        raise ValueError("vector queue preparation receipt unavailable") from exc
    if actual != expected:
        raise ValueError("vector queue preparation authority differs")


def _prepare_queued_retry(repository, jobs_root, run_id, *, cancellation_token, contract, compiler, prefix):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = capture_delivery_authorities(repository, before, _contract=contract,
                                               cancellation_token=cancellation_token)
    run = before["run"]
    _require_queue_ancestors(authorities, contract)
    if (run.get("status") != "pending" or any(k.startswith("tpe_") for k in run)):
        raise ValueError("seeded workspace preparation requires an unused pending direct child")
    root = Path(jobs_root).absolute() / run_id
    if plain_path(io_path(root.parent).resolve(strict=True)) != root.parent:
        raise ValueError("seeded workspace parent redirected")
    # Compile against the existing parent, as admission does: validation is
    # read-only and its envelope is discarded before materializing the child.
    compiler(before["order"], root.parent, run_id)
    intent = _workspace_intent(prefix, authorities)
    receipt = root / "queue-workspace.json"
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if cancellation_token is not None:
            cancellation_token.raise_if_requested(prefix + "_workspace_before_create")
        reused = os.path.lexists(io_path(root))
        if reused:
            if plain_path(io_path(root).resolve(strict=True)) != root or _read(receipt) != _bytes(intent):
                raise ValueError("seeded workspace has no matching preparation authority")
            if any(p.name not in {"queue-workspace.json", "order.json", "status.json"} for p in io_path(root).iterdir()):
                raise ValueError("seeded workspace preparation already consumed")
        else:
            io_path(root).mkdir()
            _publish(receipt, intent)
        for name, value in (("order.json", before["order"]), ("status.json", run)):
            path = root / name
            if os.path.lexists(io_path(path)):
                if _read(path) != _bytes(value):
                    raise ValueError("seeded workspace replica differs; refusing overwrite")
            else:
                _publish(path, value)
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(prefix + "_workspace_after_" + name)
        repository._assert_authority(connection, authorities)
    return {"run": copy.deepcopy(run), "reused": reused, "dispatch_authorized": False}


def _transition(repository, jobs_root, run_id, *, start, reason, cancellation_token,
                contract, compiler, root_only=False, retry_only=False):
    if type(start) is not bool or not isinstance(reason, str) or len(reason) > 1024 or (start and reason):
        raise ValueError("queue transition requires explicit start or bounded cancellation reason")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") not in {"pending", "running", "canceled"}
            or run.get("device") != "cpu" or run.get("internal_execution_contract") != contract
            or any(k.startswith("tpe_") for k in run)):
        raise ValueError("queue transition requires a fresh registered TPE Run")
    authorities = capture_delivery_authorities(repository, before, _contract=contract)
    if root_only and len(authorities) != 1:
        raise ValueError("this queue transition requires a root Run")
    if retry_only:
        _require_queue_ancestors(authorities, contract)
    root = Path(jobs_root).absolute() / run_id
    if plain_path(io_path(root).resolve(strict=True)) != root:
        raise ValueError("queue workspace redirected")
    order_raw = _read(root / "order.json")
    if _decode(order_raw) != before["order"]:
        raise ValueError("queue order replica differs")
    compiler(before["order"], root, run_id)
    receipt = root / "queue-transition.json"
    status = root / "status.json"
    committed = False
    bind_workspace = retry_only and contract == MULTI_CONTRACT
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if (any(p.name.startswith(("tpe", "seeded-tpe")) for p in io_path(root).iterdir())
                or _read(root / "order.json") != order_raw):
            raise ValueError("queue attempt already used or order changed")
        raw_status = _read(status)
        if os.path.lexists(io_path(receipt)):
            entry = _decode(_read(receipt))
            keys = {"version", "before_run", "start", "reason", "at", "order_sha256", "authority_sha256", "status_sha256"}
            if (not isinstance(entry, dict) or set(entry) != keys or entry["version"] != "tpe-queue-transition-v1"
                    or type(entry["start"]) is not bool or entry["start"] != start or entry["reason"] != reason
                    or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "pending"
                    or entry["before_run"].get("job_id") != run_id
                    or entry["order_sha256"] != hashlib.sha256(order_raw).hexdigest()
                    or not isinstance(entry["at"], str) or datetime.fromisoformat(entry["at"]).tzinfo is None):
                raise ValueError("queue transition intent differs")
            original = (*authorities[:-1], {"order": before["order"], "run": entry["before_run"]})
            if entry["authority_sha256"] != _digest(original):
                raise ValueError("queue transition ancestry differs")
            if bind_workspace:
                _require_multi_workspace(root, original)
        else:
            if run["status"] != "pending" or _decode(raw_status) != run:
                raise ValueError("queue transition needs its original pending replica")
            original = authorities
            if bind_workspace:
                _require_multi_workspace(root, original)
            entry = {"version": "tpe-queue-transition-v1", "before_run": run, "start": start, "reason": reason,
                     "at": datetime.now(timezone.utc).isoformat(), "order_sha256": hashlib.sha256(order_raw).hexdigest(),
                     "authority_sha256": _digest(authorities), "status_sha256": hashlib.sha256(raw_status).hexdigest()}
            _publish(receipt, entry)
        final = _final(entry)
        if run == entry["before_run"]:
            if hashlib.sha256(raw_status).hexdigest() != entry["status_sha256"]:
                raise ValueError("pending queue replica changed")
            repository._upsert_run(connection, final)
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("tpe_queue_before_commit")
            if bind_workspace:
                _require_multi_workspace(root, original)
            committed = True
        elif run != final:
            raise ValueError("queue transition cannot overwrite a newer lifecycle")
    # A failed replica write never rolls back the committed lifecycle. Repair
    # requires the exact known old bytes and the same immutable receipt.
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, (*authorities[:-1], {"order": before["order"], "run": final}))
        if _read(receipt) != _bytes(entry):
            raise ValueError("queue receipt changed before replication")
        if bind_workspace:
            _require_multi_workspace(root, original)
        raw_status = _read(status)
        if raw_status != _bytes(final):
            if hashlib.sha256(raw_status).hexdigest() != entry["status_sha256"]:
                raise ValueError("queue replica changed outside owning transition")
            pending = root / "queue-status.pending.json"
            if os.path.lexists(io_path(pending)):
                if _read(pending) != _bytes(final):
                    raise ValueError("pending queue replica differs")
            else:
                _publish(pending, final)
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("tpe_queue_before_status_replace")
            if bind_workspace:
                _require_multi_workspace(root, original)
            os.replace(io_path(pending), io_path(status))
    return {"run": copy.deepcopy(final), "dispatch_authorized": committed and start, "reused": not committed}
