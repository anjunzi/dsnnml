"""Owning failure close with restartable database-first status replication."""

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
from dsnnml.service.tpe_failure import (
    inspect_closed_training_retry_failure,
    inspect_training_retry_failure,
)
from dsnnml.service.tpe_journal import _bytes


def _digest(value):
    return hashlib.sha256(_bytes(value)).hexdigest()


def _check(token, point):
    if token is not None:
        token.raise_if_requested(point)


def _final(entry):
    return {**entry["before_run"], "status": entry.get("terminal_status", "failed"),
            "finished_at": entry["finished_at"], "error": entry["error"]}


def _replicate(repository, root, directory, entry, token, capture=capture_delivery_authorities):
    """Repair only this committed Run's unchanged old replica, under owner CAS."""
    before = repository.get_run_with_order(root.name)
    authorities = capture(repository, before, cancellation_token=token)
    final = _final(entry)
    if before["run"] != final:
        raise ValueError("failure replication differs from committed Run")
    status = root / "status.json"
    if plain_path(io_path(status).resolve(strict=True)) != plain_path(status):
        raise ValueError("failure status replica is redirected")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        raw = _read(status)
        if raw == _bytes(final):
            return
        if hashlib.sha256(raw).hexdigest() != entry["status_before_sha256"]:
            raise ValueError("failure status changed outside owning close")
        pending = directory / "status.pending.json"
        if os.path.lexists(io_path(pending)):
            if _read(pending) != _bytes(final):
                raise ValueError("pending failure replica differs")
        else:
            _publish(pending, final)
        _check(token, "tpe_failure_before_status_replace")
        os.replace(io_path(pending), io_path(status))


def close_training_retry_failure(repository, jobs_root, run_id, *, error, cancellation_token=None,
                                 _precommit_check=None):
    """Close only settled training failure; cancellation has a separate lifecycle."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="tpe-failure-completion", inspect_running=inspect_training_retry_failure,
        inspect_closed=inspect_closed_training_retry_failure, precommit_check=_precommit_check)


def close_multi_training_retry_failure(repository, jobs_root, run_id, *, error, canceled=False, cancellation_token=None):
    """Close one proven vector training outcome; retain evidence and cumulative bill."""
    from dsnnml.service.tpe_failure import inspect_multi_training_retry_failure
    from dsnnml.service.tpe_order_contract import MULTI_CONTRACT

    if type(canceled) is not bool:
        raise ValueError("vector training canceled flag must be boolean")

    def capture(repo, before, *, cancellation_token=None):
        return capture_delivery_authorities(repo, before, cancellation_token=cancellation_token, _contract=MULTI_CONTRACT)

    def running(repo, root, key, *, cancellation_token=None):
        return inspect_multi_training_retry_failure(repo, root, key, canceled=canceled, cancellation_token=cancellation_token)

    def closed(repo, root, key, *, cancellation_token=None):
        return inspect_multi_training_retry_failure(repo, root, key, canceled=canceled, closed=True,
                                                     cancellation_token=cancellation_token)

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="tpe-training-cancellation-completion" if canceled else "tpe-failure-completion",
        inspect_running=running, inspect_closed=closed, terminal_status="canceled" if canceled else "failed", _capture=capture)


def close_training_retry_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Close only a revalidated canceled training execution, never a failed retry."""
    from dsnnml.service.tpe_failure import (
        inspect_closed_training_retry_cancellation,
        inspect_training_retry_cancellation,
    )

    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="tpe-training-cancellation-completion", inspect_running=inspect_training_retry_cancellation,
        inspect_closed=inspect_closed_training_retry_cancellation, terminal_status="canceled")


def close_delivery_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close a revalidated selected-export or publication failure, never retrain."""
    from dsnnml.service.tpe_delivery_failure import (
        inspect_closed_delivery_failure,
        inspect_delivery_failure,
    )

    selected = "tpe_selection_settlement" in repository.get_run_with_order(run_id)["run"]

    def replica_recheck():
        run = repository.get_run(run_id)
        if (selected and "tpe_publication_settlement" not in run and isinstance(run.get("tpe_export_settlement"), dict)
                and run["tpe_export_settlement"].get("phase") in {"interrupted", "failed", "commit_uncertain"}):
            from dsnnml.service.linux_tpe_reconcile import inspect_export_replica_stop

            inspect_export_replica_stop(repository, jobs_root, run_id)

    if selected and repository.get_run(run_id).get("status") == "failed":
        replica_recheck()

    def recheck():
        # Reprove actual selection, downstream stops and cumulative costs inside
        # the ancestor transaction, including after the final cancellation hook.
        inspect_delivery_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                recheck()
            if point == "tpe_failure_before_status_replace":
                replica_recheck()

    return _close_failure(repository, jobs_root, run_id, error=error,
        cancellation_token=FinalRecheck() if selected else cancellation_token,
        directory_name="tpe-delivery-failure-completion", inspect_running=inspect_delivery_failure,
        inspect_closed=inspect_closed_delivery_failure, precommit_check=recheck if selected else None)


def close_multi_delivery_failure(repository, jobs_root, run_id, *, error, canceled=False, cancellation_token=None):
    """Close only a revalidated vector delivery failure; preserve all artifacts."""
    from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
    from dsnnml.service.tpe_order_contract import MULTI_CONTRACT

    if type(canceled) is not bool:
        raise ValueError("multi delivery canceled flag must be boolean")

    def capture(repo, before, *, cancellation_token=None):
        return capture_delivery_authorities(repo, before, cancellation_token=cancellation_token, _contract=MULTI_CONTRACT)

    def running(repo, root, key, *, cancellation_token=None):
        return inspect_multi_delivery_failure(repo, root, key, canceled=canceled, cancellation_token=cancellation_token)

    def closed(repo, root, key, *, cancellation_token=None):
        return inspect_multi_delivery_failure(repo, root, key, canceled=canceled, closed=True,
                                             cancellation_token=cancellation_token)

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="tpe-delivery-cancellation-completion" if canceled else "tpe-delivery-failure-completion",
        inspect_running=running, inspect_closed=closed, terminal_status="canceled" if canceled else "failed",
        _capture=capture)


def close_delivery_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Close a proven export cancellation using its ordinary or recovery evidence."""
    from dsnnml.service.tpe_delivery_failure import (
        inspect_closed_delivery_cancellation,
        inspect_delivery_cancellation,
    )

    selected = "tpe_selection_settlement" in repository.get_run_with_order(run_id)["run"]

    def replica_recheck():
        run = repository.get_run(run_id)
        if (selected and "tpe_publication_settlement" not in run and isinstance(run.get("tpe_export_settlement"), dict)
                and (run["tpe_export_settlement"].get("phase") == "canceled"
                     or (run["tpe_export_settlement"].get("phase") == "commit_uncertain"
                         and run["tpe_export_settlement"].get("terminal_phase") == "canceled"))):
            from dsnnml.service.linux_tpe_reconcile import inspect_export_replica_stop

            inspect_export_replica_stop(repository, jobs_root, run_id)

    if selected and repository.get_run(run_id).get("status") == "canceled":
        replica_recheck()

    def recheck():
        inspect_delivery_cancellation(repository, jobs_root, run_id, cancellation_token=cancellation_token)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                recheck()
            if point == "tpe_failure_before_status_replace":
                replica_recheck()

    return _close_failure(repository, jobs_root, run_id, error=reason,
        cancellation_token=FinalRecheck() if selected else cancellation_token,
        directory_name="tpe-delivery-cancellation-completion", inspect_running=inspect_delivery_cancellation,
        inspect_closed=inspect_closed_delivery_cancellation, terminal_status="canceled",
        precommit_check=recheck if selected else None)


def close_root_training_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close only a failed root terminal proven against its owned stop."""
    from dsnnml.service.tpe_failure import (
        inspect_closed_root_training_failure,
        inspect_root_training_failure,
    )

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="tpe-root-failure-completion", inspect_running=inspect_root_training_failure,
        inspect_closed=inspect_closed_root_training_failure)


def close_root_training_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Persist a proven stopped canceled root; never grant recovery or new budget."""
    from dsnnml.service.tpe_failure import (
        inspect_closed_root_training_cancellation,
        inspect_root_training_cancellation,
    )

    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="tpe-root-cancellation-completion", inspect_running=inspect_root_training_cancellation,
        inspect_closed=inspect_closed_root_training_cancellation, terminal_status="canceled")


def close_root_training_interruption(repository, jobs_root, run_id, *, error, cancellation_token=None,
                                     _precommit_check=None):
    """Close an owned abnormal stop; missing terminal never authorizes recovery."""
    from dsnnml.service.tpe_failure import (
        inspect_closed_root_training_interruption,
        inspect_root_training_interruption,
    )

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="tpe-root-interruption-completion", inspect_running=inspect_root_training_interruption,
        inspect_closed=inspect_closed_root_training_interruption, precommit_check=_precommit_check)


def close_multi_root_training_failure(repository, jobs_root, run_id, *, error, mode="failed", cancellation_token=None):
    """Close a proven vector root outcome; no new Run or recovery permission."""
    from dsnnml.service.tpe_failure import inspect_multi_root_training_failure
    from dsnnml.service.tpe_order_contract import MULTI_CONTRACT

    if mode not in {"failed", "canceled", "interrupted"}:
        raise ValueError("unsupported multi root training failure mode")

    def capture(repo, before, *, cancellation_token=None):
        return capture_delivery_authorities(repo, before, cancellation_token=cancellation_token, _contract=MULTI_CONTRACT)

    def running(repo, root, key, *, cancellation_token=None):
        return inspect_multi_root_training_failure(repo, root, key, mode=mode, cancellation_token=cancellation_token)

    def closed(repo, root, key, *, cancellation_token=None):
        return inspect_multi_root_training_failure(repo, root, key, mode=mode, closed=True,
                                                   cancellation_token=cancellation_token)

    directory = {"failed": "tpe-root-failure-completion", "canceled": "tpe-root-cancellation-completion",
                 "interrupted": "tpe-root-interruption-completion"}[mode]
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name=directory, inspect_running=running, inspect_closed=closed,
        terminal_status="canceled" if mode == "canceled" else "failed", _capture=capture)


def _close_failure(repository, jobs_root, run_id, *, error, cancellation_token,
                   directory_name, inspect_running, inspect_closed, terminal_status="failed", precommit_check=None,
                   _capture=capture_delivery_authorities):
    """Reprove and close; replay repairs only a pinned database-committed replica.

    Uncommitted intent is reused only if actual running evidence is still exact.
    Cancellation or I/O failure never undoes a committed failed lifecycle. This
    uses a stage-specific inspector and never turns user cancellation into failure.
    """
    if terminal_status not in {"failed", "canceled"}:
        raise ValueError("unsupported stopped lifecycle")
    if not isinstance(error, str) or not error.strip() or len(error) > 1024:
        raise ValueError("failure close requires a bounded nonempty error")
    _check(cancellation_token, "tpe_failure_close_entry")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = _capture(repository, before, cancellation_token=cancellation_token)
    root = Path(jobs_root).absolute() / run_id
    directory = root / directory_name
    if (plain_path(io_path(root).resolve(strict=True)) != plain_path(root)
            or (os.path.lexists(io_path(directory))
                and plain_path(io_path(directory).resolve(strict=True)) != plain_path(directory))):
        raise ValueError("failure completion workspace is redirected")
    reused = os.path.lexists(io_path(directory))
    has_entry = os.path.lexists(io_path(directory / "entry.json"))
    missing_final = False
    if reused and not has_entry and (before["run"].get("status") != "running" or any(io_path(directory).iterdir())):
        raise ValueError("partial failure directory has no recoverable complete intent")
    if has_entry:
        entry = _decode(_read(directory / "entry.json"))
        keys = {"version", "run_id", "before_run", "evidence", "order_sha256", "status_before_sha256", "finished_at", "error"}
        if terminal_status == "canceled":
            keys.add("terminal_status")
        if (not isinstance(entry, dict) or set(entry) != keys or entry.get("terminal_status", "failed") != terminal_status
                or entry["version"] != "tpe-failure-completion-v1"
                or entry["run_id"] != run_id or entry["error"] != error or not isinstance(entry["before_run"], dict)
                or entry["before_run"].get("status") != "running" or entry["order_sha256"] != _digest(before["order"])
                or not isinstance(entry["evidence"], dict) or not isinstance(entry["finished_at"], str)):
            raise ValueError("failure completion intent differs")
        if datetime.fromisoformat(entry["finished_at"]).tzinfo is None:
            raise ValueError("failure completion timestamp lacks timezone")
        original = (*authorities[:-1], {"order": before["order"], "run": entry["before_run"]})
        missing_final = not os.path.lexists(io_path(directory / "run.json"))
        if (entry["evidence"]["authority_sha256"] != _digest(original)
                or (missing_final and before["run"].get("status") != "running")
                or (not missing_final and _read(directory / "run.json") != _bytes(_final(entry)))):
            raise ValueError("failure completion ancestry or final snapshot differs")
    else:
        evidence = inspect_running(repository, jobs_root, run_id, cancellation_token=cancellation_token)
        if terminal_status == "failed" and evidence["phase"] == "canceled":
            raise ValueError("canceled training requires its separate canceled lifecycle")
        if evidence["authority_sha256"] != _digest(authorities):
            raise ValueError("failure authority changed before intent")
        entry = {"version": "tpe-failure-completion-v1", "run_id": run_id, "before_run": before["run"],
                 "evidence": evidence, "order_sha256": _digest(before["order"]),
                 "status_before_sha256": hashlib.sha256(_read(root / "status.json")).hexdigest(),
                 "finished_at": datetime.now(timezone.utc).isoformat(), "error": error}
        if terminal_status == "canceled":
            entry["terminal_status"] = terminal_status
        if not reused:
            io_path(directory).mkdir()
        _publish(directory / "entry.json", entry)
        _publish(directory / "run.json", _final(entry))
    if terminal_status == "failed" and entry["evidence"].get("phase") == "canceled":
        raise ValueError("canceled training requires its separate canceled lifecycle")
    if terminal_status == "canceled" and entry["evidence"].get("phase") != "canceled":
        raise ValueError("canceled lifecycle requires canceled terminal evidence")
    final = _final(entry)
    if before["run"]["status"] == "running":
        if before["run"] != entry["before_run"]:
            raise ValueError("running failure intent was superseded")
        if inspect_running(repository, jobs_root, run_id, cancellation_token=cancellation_token) != entry["evidence"]:
            raise ValueError("failure evidence changed before commit")
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            if missing_final:
                if _read(directory / "entry.json") != _bytes(entry):
                    raise ValueError("partial failure intent changed before snapshot repair")
                _check(cancellation_token, "tpe_failure_before_snapshot_repair")
                _publish(directory / "run.json", final)
            if (_read(directory / "entry.json") != _bytes(entry) or _read(directory / "run.json") != _bytes(final)
                    or hashlib.sha256(_read(root / "status.json")).hexdigest() != entry["status_before_sha256"]):
                raise ValueError("failure close files changed before commit")
            if precommit_check is not None:
                precommit_check()
            repository._upsert_run(connection, final)
            _check(cancellation_token, "tpe_failure_before_commit")
    elif before["run"] != final:
        raise ValueError("failure close cannot overwrite another lifecycle")
    _replicate(repository, root, directory, entry, cancellation_token, _capture)
    proved = inspect_closed(repository, jobs_root, run_id, cancellation_token=cancellation_token)
    if {k: v for k, v in proved.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("closed failure differs from original stopped evidence")
    if _read(directory / "entry.json") != _bytes(entry) or _read(directory / "run.json") != _bytes(final):
        raise ValueError("failure completion files changed during final verification")
    return copy.deepcopy(final), reused
